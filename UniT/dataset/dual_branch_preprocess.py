"""冻结 GelSight v2 双分支预处理，单文件独立运行。

检测顺序、参数、GrabCut 随机种子及修复流程均来自已验证的精简版 v2。
不读取数据集或标注，不写文件，不在导入时执行处理；只依赖 NumPy/OpenCV
及 Python 标准库。修复图是表面估计，不能视为真实无 Marker 图像。

接口：
* preprocess_dual_branch: 原图检测/修复后缩放，返回模型使用的三个 HWC 数组。
* preprocess_rgb: 原分辨率 uint8 结果、两个独立掩码、实例和诊断。
* detect_markers: 原分辨率轮廓分割；不确定区域只报告，不补画掩码。
* separate_tactile_image: 兼容现有 Dataset，由 Dataset 自行缩放和归一化。

多进程 DataLoader 的每个进程有独立 OpenCV 随机状态；本接口不保证线程并发
GrabCut 的随机状态隔离。处理异常会抛出，不以空掩码或原图伪装成功。
"""
from dataclasses import dataclass, asdict
from numbers import Integral
import time

import cv2
import numpy as np



# 冻结参数；不得为适配 Dataset 改动数值。
@dataclass(frozen=True)
class Config:
    seed_distance: float = 3.5
    tail_distance: float = 2.0
    tail_core_gap: float = 4.0
    crop_margin: int = 8
    grabcut_iterations: int = 3
    min_area: int = 35
    max_area: int = 230
    max_size: int = 25
    max_seed_area: int = 110
    min_solidity: float = .72
    max_elongation: float = 2.5
    repair_padding: int = 2
    inpaint_radius: int = 3

DEFAULT=Config()

CFG=dict(background_kernel=27,absolute_floor=5,relative_threshold=.17,min_area=12,max_area=230,max_size=25,reference_search=11)

GRABCUT_RANDOM_SEED = 20261019


def _validate_rgb(rgb):
    """只校验，不改变通道、像素值或类型；错误中保留实际形状。"""
    rgb = np.asarray(rgb)
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or rgb.shape[0] == 0 or rgb.shape[1] == 0):
        raise ValueError('需要非空 uint8 RGB [H,W,3]，得到 dtype=%s, shape=%s'
                         % (rgb.dtype, rgb.shape))
    return rgb


def _adaptive_response(rgb):
    """
    Marker 检测第一阶段, 计算相对暗度、绝对暗度
    按通道估计背景，使用第二大的通道相对暗度，减少单通道阴影响应
    输出: 相对暗度、绝对暗度
    """
    bg=cv2.medianBlur(rgb,CFG['background_kernel']).astype(np.float32) # 中值滤波估计背景
    delta=np.maximum(bg-rgb.astype(np.float32),0) # 计算各通道的绝对暗度
    relative=delta/np.maximum(bg,25) # 计算各通道的相对暗度, 避免除零
    return np.sort(relative,axis=2)[:,:,1], np.sort(delta,axis=2)[:,:,1] # 取中间值, 返回大小为 H*W


def _adaptive_components(binary,score):
    """
    Marker 检测第一阶段, 利用候选二值图进行8连通域分析并筛选, 选出足够像marker的暗色区域
    不做 opening, 不强制圆形, 保留真实分割边缘和不规则形状
    输入: 候选二值图, 相对暗度图
    输出: 通过8连通域筛选的marker信息列表
    """
    n,labels,stats,centers=cv2.connectedComponentsWithStats(binary.astype(np.uint8),8) # OpenCV 8连通域分析调用 -> 连通域数量、连通域标签、外接矩形和连通域面积、连通域质心坐标
    result=[]
    for k in range(1,n):
        x,y,w,h,area=map(int,stats[k]); cx,cy=map(float,centers[k])
        if not(CFG['min_area']<=area<=CFG['max_area'] and max(w,h)<=CFG['max_size'] and .3<=w/max(h,1)<=3 and area/(w*h)>=.25): continue # 限制面积、尺寸、长宽比、填充率
        region=labels==k # labels也是H*W形式, 当前连通域设置为True
        if np.percentile(score[region],80)<.25: continue # 限制暗度强度
        result.append(dict(x=cx,y=cy,area=area,region=region,confidence=float(np.percentile(score[region],80)))) # 通过筛选的区域加入result
    return result


def _adaptive_detect(rgb,anchors=None):
    """
    Marker 检测第一阶段, 初步筛选
    输出: 第一阶段筛选出的二值掩码, Marker信息列表, 不确定区域坐标列表
    """
    score,absolute=_adaptive_response(rgb) # 得到每个像素的相对暗度和绝对暗度
    blobs=_adaptive_components((score>=CFG['relative_threshold'])&(absolute>=CFG['absolute_floor']),score) # 得到8连通域后的marker信息列表
    uncertain=[]
    if anchors is not None: # 没有提供anchors, 该分支并不执行
        # 参考点仅引导局部搜索，低阈值候选也必须满足面积、紧致度、暗度证据
        weak=_adaptive_components((score>=.11)&(absolute>=4),score)
        for ax,ay in anchors:
            if any(np.hypot(b['x']-ax,b['y']-ay)<11 for b in blobs): continue
            candidates=[b for b in weak if np.hypot(b['x']-ax,b['y']-ay)<CFG['reference_search']]
            if candidates:
                b=min(candidates,key=lambda b:np.hypot(b['x']-ax,b['y']-ay))
                if not any(np.hypot(b['x']-v['x'],b['y']-v['y'])<8 for v in blobs): blobs.append(b)
            else: uncertain.append([float(ax),float(ay)])
    mask=np.zeros(rgb.shape[:2],np.uint8) # 全部归为黑色0
    for b in blobs: mask[b['region']]=255 # 将所有通过筛选的区域标记为白色255
    return mask,blobs,uncertain


def _component_at(binary, seed):
    """
    调用OpenCV 8连通域分析, 查看核心种子覆盖的位置属于哪些连通域编号, 只有一个时才保留
    输入: ROI内的前景区域掩码, 核心种子掩码
    输出: 第二阶段分割后的二值掩码
    """
    n,labels,stats,centers=cv2.connectedComponentsWithStats(binary.astype(np.uint8),8)
    ids=np.unique(labels[seed]); ids=ids[ids>0] # 保留大于0的编号
    if len(ids)!=1: return None
    return labels==ids[0]


def _local_fit(rgb, component, seed):
    """围绕被拒区域拟合二次背景，迭代降低暗离群像素权重。"""
    yy,xx=np.indices(component.shape,dtype=np.float32)
    xx=(xx-xx.mean())/max(xx.max(),1); yy=(yy-yy.mean())/max(yy.max(),1)
    design=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1)
    valid=~cv2.dilate(seed.astype(np.uint8),np.ones((13,13),np.uint8)).astype(bool)
    if valid.sum()<30: return None
    a=design[valid]; b=rgb[valid].astype(np.float32); weights=np.ones(len(a))
    for _ in range(4):
        coef=np.linalg.lstsq(a*weights[:,None],b*weights[:,None],rcond=None)[0]
        residual=np.median(b-a@coef,axis=1)
        weights=np.where(residual < -8,.1,1.)
    bg=np.clip(design@coef,25,255)
    score=np.sort(np.maximum(bg-rgb,0)/bg,axis=2)[:,:,1]
    return _component_at((score>=.17)&component,seed)


def _segment(rgb, region, seed, method, cfg):
    """
    Marker 检测第二阶段
    输入: RGB uint8, 第一阶段的二值掩码, 核心种子掩码, 分割方法, 配置参数
    输出: 第二阶段分割后的二值掩码
    """
    dt=cv2.distanceTransform(region.astype(np.uint8),cv2.DIST_L2,5) # 计算D边界
    core_gap=cv2.distanceTransform((~seed).astype(np.uint8),cv2.DIST_L2,5) # 计算D核心
    tail=(dt<=cfg.tail_distance)&(core_gap>=cfg.tail_core_gap)&region # 选出尾部候选
    if method=='fit': return _local_fit(rgb,region,seed)
    if method=='neck':
        # 独立形态学对照：切除远离种子的薄连接，不据网格画圆
        return _component_at(region&~tail,seed)
    if method=='watershed':
        markers=np.zeros(region.shape,np.int32)
        markers[~region|tail]=1; markers[seed]=2
        cv2.watershed(np.ascontiguousarray(rgb),markers)
        return _component_at((markers==2)&region,seed)
    if method=='grabcut': # 记录GrabCut的四类标签
        trimap=np.full(region.shape,cv2.GC_BGD,np.uint8) # 整块ROI设为确定背景
        trimap[region]=cv2.GC_PR_FGD # region为True的区域设为可能前景
        trimap[tail]=cv2.GC_BGD # 尾部候选设为确定背景
        trimap[seed]=cv2.GC_FGD # 核心种子设为确定前景
        bg=np.zeros((1,65),np.float64); fg=np.zeros((1,65),np.float64) # 创建GMM参数存储空间, 5个分量、1个权重、3个均值、9个协方差
        cv2.setRNGSeed(20261019) # 固定 OpenCV 随机种子以便复现；不在并发调用中共享状态
        cv2.grabCut(np.ascontiguousarray(rgb),trimap,None,bg,fg,cfg.grabcut_iterations,cv2.GC_INIT_WITH_MASK) # 调用opencv GrabCut算法
        return _component_at(((trimap==cv2.GC_FGD)|(trimap==cv2.GC_PR_FGD))&region,seed)
    raise ValueError(method)


def detect_markers(rgb, method='grabcut', config=DEFAULT):
    """
    Marker 检测第二阶段的入口, 及其他判定处理
    RGB uint8 -> contour_mask(第一+第二阶段完整的二值掩码图), instances, uncertain, diagnostics。

    contour_mask不扩张；instances中region是原尺寸bool区域。仅处理v1拒绝区域。
    uncertain只报告证据不足的位置，不进入修复掩码。线程并行需隔离OpenCV随机状态。
    """
    rgb = _validate_rgb(rgb)
    if method not in ('grabcut', 'fit', 'neck', 'watershed'):
        raise ValueError('未知分割方法: %s' % method)
    t=time.perf_counter()
    contour,base_blobs,_=_adaptive_detect(rgb) # 得到第一阶段接受的二值掩码、Marker信息列表
    score,absolute=_adaptive_response(rgb) # 得到像素图的像素暗度和绝对暗度
    binary=(score>=.17)&(absolute>=5) # 得到候选二值图, 比contour大
    n,labels,stats,centers=cv2.connectedComponentsWithStats(binary.astype(np.uint8),8) # 调用opencv 8连通域分析
    instances=[dict(b,source='adaptive') for b in base_blobs]
    uncertain=[]; recovery=[]
    for k in range(1,n): # 遍历每个连通域
        x,y,w,h,area=map(int,stats[k])
        if area<config.min_area or np.any(contour[labels==k]): continue # 连通域太小的、第一阶段已经检测出来的, 不需要进入第二阶段
        # 计算ROI
        x0=max(0,x-config.crop_margin); y0=max(0,y-config.crop_margin)
        x1=min(rgb.shape[1],x+w+config.crop_margin); y1=min(rgb.shape[0],y+h+config.crop_margin)
        region=labels[y0:y1,x0:x1]==k # 暗色连通域为True, ROI内其他为False
        distance=cv2.distanceTransform(region.astype(np.uint8),cv2.DIST_L2,5) # 调用opencv欧式距离变换算法计算D边界
        seeds=(distance>=config.seed_distance).astype(np.uint8) # 选出核心种子候选
        ns,sl,ss,sc=cv2.connectedComponentsWithStats(seeds,8) # 再次进行8连通域分析
        if ns==1: continue  # 只有背景没有前景, 不需进入第二阶段
        if ns!=2: # 存在多个核心, 加入uncertain
            uncertain.append(dict(reason='multiple_thick_cores',bbox=[x,y,w,h],cores=ns-1)); continue
        sx,sy,sw,sh,sa=map(int,ss[1]); seed=sl==1 # ss[1]前景 ss[0]背景 得到核心种子掩码
        point=[float(sc[1,0]+x0),float(sc[1,1]+y0)] # 局部ROI坐标转换为全局坐标
        if sa>config.max_seed_area or max(sw,sh)>18 or not .4<=sw/max(sh,1)<=2.5: # 检查核心形状是否合理
            uncertain.append(dict(reason='noncompact_seed',center=point,bbox=[x,y,w,h])); continue
        
        local=_segment(rgb[y0:y1,x0:x1],region,seed,method,config) # 第二阶段分割后的marker掩码
        reason=None
        if local is None or not local.any(): reason='segmentation_failed' # 是否有有效的前景区域
        else:
            yy,xx=np.where(local); bw=int(xx.max()-xx.min()+1); bh=int(yy.max()-yy.min()+1) # 得到前景及其外接矩形参数
            coords=np.column_stack([xx,yy]).astype(np.int32)
            hull_area=cv2.contourArea(cv2.convexHull(coords)) # 计算能够包住这些点的最小凸边形 -> 计算该凸包的面积
            # 像素面积/几何凸包面积上限截断，仅用作紧致度代理
            solidity=min(1.,len(xx)/max(hull_area,1))
            # 对分割后的marker也有要求
            if not(config.min_area<=len(xx)<=config.max_area and max(bw,bh)<=config.max_size and 1/config.max_elongation<=bw/max(bh,1)<=config.max_elongation): reason='size_or_aspect'
            elif solidity<config.min_solidity: reason='irregular_tail'
            elif np.any(local[0]) or np.any(local[-1]) or np.any(local[:,0]) or np.any(local[:,-1]): reason='touches_crop'
        if reason:
            uncertain.append(dict(reason=reason,center=point,bbox=[x,y,w,h])); continue
        full=np.zeros(rgb.shape[:2],bool); full[y0:y1,x0:x1]=local # 先创建全图的, 再把局部local赋值过来
        yy,xx=np.where(full)
        blob=dict(x=float(xx.mean()),y=float(yy.mean()),area=int(full.sum()),region=full,source=method,confidence=float(np.percentile(score[full],80))) # 创建一个成功恢复的marker列表
        instances.append(blob); contour[full]=255
        recovery.append(dict(center=[blob['x'],blob['y']],area=blob['area'],bbox=[x,y,w,h],seed_center=point,solidity=solidity))
    return contour,instances,uncertain,dict(method=method,recovered=recovery,ms=(time.perf_counter()-t)*1000,parameters=asdict(config))


def preprocess_rgb(rgb, method='grabcut', config=DEFAULT):
    """
    局部膨胀和Telea图像修复
    """
    rgb = _validate_rgb(rgb)
    contour,instances,uncertain,diagnostics=detect_markers(rgb,method,config) # 得到marker掩码contour
    pad=config.repair_padding
    repair=cv2.dilate(contour,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*pad+1,2*pad+1))) # 进行局部膨胀 opencv形成椭圆形结构元素 -> 执行形态学膨胀 得到膨胀后的掩码
    t=time.perf_counter(); surface=cv2.inpaint(rgb,repair,config.inpaint_radius,cv2.INPAINT_TELEA) # 执行opencv Telea算法进行修复
    diagnostics['inpaint_ms']=(time.perf_counter()-t)*1000
    return dict(original_rgb=rgb.copy(),contour_mask=contour,repair_mask=repair,surface_rgb=surface,instances=instances,uncertain=uncertain,diagnostics=diagnostics)


def preprocess_dual_branch(
    rgb_uint8,
    resized_image_shape=(128, 160),
    *,
    return_debug=False,
    second_branch_mode="binary_marker",
):
    """构造原始 RGB、Surface 和第二分支输入。

    second_branch_mode:
        binary_marker:
            旧方案，单通道二值图，float32 {0, 1}。
        binary_marker_3ch:
            三通道重复二值图，用于参数量匹配的对照实验。
        rgb_residual:
            三通道有符号差异图，R = X - S，float32 [-1, 1]。

    X、S 均先 /255，再用相同的 INTER_LINEAR 缩放。
    rgb_residual 模式在最终网络输入尺寸下计算 R。
    marker_image 是兼容旧接口的字段名，不代表第二分支始终是 Marker。

    return_debug=True 时仍返回原有检测、修复诊断信息。
    """
    allowed_modes = {
        "binary_marker",
        "binary_marker_3ch",
        "rgb_residual",
    }
    if second_branch_mode not in allowed_modes:
        raise ValueError(
            "未知 second_branch_mode: %r；允许值为 %s"
            % (second_branch_mode, sorted(allowed_modes))
        )

    try:
        shape = tuple(resized_image_shape)
    except TypeError as exc:
        raise ValueError(
            "resized_image_shape 必须是 (height, width) 正整数"
        ) from exc

    if (
        len(shape) != 2
        or any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, Integral)
            or v <= 0
            for v in shape
        )
    ):
        raise ValueError(
            "resized_image_shape 必须是 (height, width) 正整数，得到 %r"
            % (shape,)
        )

    h, w = map(int, shape)
    rgb = _validate_rgb(rgb_uint8)

    try:
        # 继续使用同一套冻结 v2 检测、掩码膨胀和 Surface 修复。
        result = preprocess_rgb(rgb, method="grabcut", config=DEFAULT)

        original = cv2.resize(
            result["original_rgb"].astype(np.float32)
            / np.float32(255.0),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        ) # 原始rgb
        surface = cv2.resize(
            result["surface_rgb"].astype(np.float32)
            / np.float32(255.0),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        ) # 修复rgb

        if second_branch_mode == "rgb_residual":
            # 浮点减法；保留符号、RGB 通道和原始幅度。
            second_branch = original - surface
        else:
            marker = cv2.resize(
                result["contour_mask"],
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.float32) / np.float32(255.0) # 二值掩码

            second_branch = marker[..., None]
            if second_branch_mode == "binary_marker_3ch":
                second_branch = np.repeat(second_branch, 3, axis=-1)

    except cv2.error as exc:
        raise RuntimeError(
            "冻结 v2 预处理失败，RGB shape=%s, dtype=%s: %s"
            % (rgb.shape, rgb.dtype, exc)
        ) from exc

    branches = {
        "image": np.ascontiguousarray(original, dtype=np.float32),
        "surface_image": np.ascontiguousarray(surface, dtype=np.float32),
        "marker_image": np.ascontiguousarray(
            second_branch, dtype=np.float32
        ),
    }

    return (branches, result) if return_debug else branches


def separate_tactile_image(rgb):
    """兼容现有 Dataset：返回 (未扩张轮廓, uint8 修复 RGB, centers)。

    前两项保持原分辨率，调用方继续负责缩放及归一化。
    centers 保留旧三元组格式 (x,y,radius)，其中 radius 改为由真实像素面积
    计算的等面积半径，仅供诊断，绝不用于绘制掩码。中心保留浮点精度。
    需要完整实例轮廓和不确定性时，请使用 preprocess_rgb 或 return_debug。
    """
    result = preprocess_rgb(rgb, method='grabcut', config=DEFAULT)
    centers = [(b['x'], b['y'], float(np.sqrt(b['area'] / np.pi)))
               for b in result['instances']]
    return result['contour_mask'], result['surface_rgb'], centers

