from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class TrendDescriptor:
    name: str
    label: str
    description: str
    chinese_name: str
    chinese_desc: str


@dataclass
class RateDescriptor:
    name: str
    label: str
    description: str
    chinese_name: str
    chinese_desc: str


@dataclass
class IntensityDescriptor:
    name: str
    label: str
    description: str
    chinese_name: str
    chinese_desc: str


@dataclass
class CompositePrototype:
    trend: TrendDescriptor
    rate: RateDescriptor
    intensity: IntensityDescriptor
    composite_label: str
    is_valid: bool = True


TREND_TIER: List[TrendDescriptor] = [
    TrendDescriptor(
        name="sustained_rise",
        label="sustained rise",
        description="The signal exhibits a monotonic upward trajectory over the observation window, indicating continuous adsorption of gas molecules onto the sensor surface.",
        chinese_name="持续上升",
        chinese_desc="信号在观测窗口内呈现单调向上的轨迹，表明气体分子持续吸附到传感器表面。"
    ),
    TrendDescriptor(
        name="gradual_decline",
        label="gradual decline",
        description="The signal shows a steady downward trend, reflecting gradual desorption or consumption of target analytes at the sensor interface.",
        chinese_name="逐渐下降",
        chinese_desc="信号呈现稳定的下降趋势，反映传感器界面处目标分析物的逐渐解吸或消耗。"
    ),
    TrendDescriptor(
        name="rise_then_fall",
        label="rise-then-fall",
        description="The signal first increases and then decreases, exhibiting a characteristic peak profile typical of adsorption-desorption kinetics in metal-oxide sensors.",
        chinese_name="先升后降",
        chinese_desc="信号先增后减，呈现典型的金属氧化物传感器吸附-解吸动力学峰值特征。"
    ),
    TrendDescriptor(
        name="stable_baseline",
        label="stable baseline",
        description="The signal remains essentially constant around a reference level, indicating no significant gas interaction or system equilibrium state.",
        chinese_name="稳定基线",
        chinese_desc="信号围绕参考水平基本保持恒定，表明无显著气体相互作用或系统平衡状态。"
    ),
]

RATE_TIER: List[RateDescriptor] = [
    RateDescriptor(
        name="rapid_surge",
        label="rapid surge",
        description="The signal changes abruptly with a steep slope, indicating fast surface reactions or high-concentration analyte exposure.",
        chinese_name="快速上升",
        chinese_desc="信号急剧变化，斜率陡峭，表明快速表面反应或高浓度分析物暴露。"
    ),
    RateDescriptor(
        name="slow_decay",
        label="slow decay",
        description="The signal decreases gradually with a shallow slope, reflecting slow desorption kinetics or diffusion-limited processes.",
        chinese_name="缓慢衰减",
        chinese_desc="信号缓慢下降，斜率平缓，反映缓慢的解吸动力学或扩散限制过程。"
    ),
    RateDescriptor(
        name="sharp_oscillation",
        label="sharp oscillation",
        description="The signal exhibits high-frequency fluctuations around a mean value, indicating transient turbulence or intermittent gas arrival.",
        chinese_name="急剧振荡",
        chinese_desc="信号在均值附近呈现高频波动，表明瞬态湍流或间歇性气体到达。"
    ),
    RateDescriptor(
        name="steady_plateau",
        label="steady plateau",
        description="The signal remains relatively constant with minimal variation, indicating a quasi-steady-state or equilibrium condition.",
        chinese_name="稳定平台",
        chinese_desc="信号相对恒定，变化极小，表明准稳态或平衡条件。"
    ),
]

INTENSITY_TIER: List[IntensityDescriptor] = [
    IntensityDescriptor(
        name="high_magnitude",
        label="high magnitude",
        description="The absolute signal response is large relative to the baseline, indicating high analyte concentration or strong sensor sensitivity.",
        chinese_name="高幅度",
        chinese_desc="相对于基线的绝对信号响应较大，表明高分析物浓度或强传感器灵敏度。"
    ),
    IntensityDescriptor(
        name="low_magnitude",
        label="low magnitude",
        description="The absolute signal response is small relative to the baseline, indicating trace-level analytes or low sensor sensitivity to the target gas.",
        chinese_name="低幅度",
        chinese_desc="相对于基线的绝对信号响应较小，表明痕量分析物或传感器对目标气体灵敏度低。"
    ),
    IntensityDescriptor(
        name="dominant_channel",
        label="dominant channel",
        description="A single sensor channel shows significantly higher response than others, indicating selective sensitivity to a specific gas component.",
        chinese_name="主导通道",
        chinese_desc="单一传感器通道响应显著高于其他通道，表明对特定气体成分的选择性灵敏度。"
    ),
    IntensityDescriptor(
        name="coordinated_response",
        label="coordinated response",
        description="Multiple sensor channels respond proportionally and simultaneously, indicating a complex mixture or matrix effect.",
        chinese_name="协同响应",
        chinese_desc="多个传感器通道响应成比例且同时发生，表明复杂混合物或基质效应。"
    ),
]


def is_physically_valid(trend: TrendDescriptor, rate: RateDescriptor, intensity: IntensityDescriptor) -> bool:
    if trend.name == "stable_baseline":
        if rate.name in ("rapid_surge", "slow_decay", "sharp_oscillation"):
            return False
    if trend.name == "sustained_rise" and rate.name == "slow_decay":
        return False
    if trend.name == "gradual_decline" and rate.name == "rapid_surge":
        return False
    if trend.name == "rise_then_fall" and rate.name == "steady_plateau":
        return False
    if trend.name == "stable_baseline" and intensity.name == "high_magnitude":
        return False
    if trend.name == "stable_baseline" and intensity.name == "dominant_channel":
        return False
    if rate.name == "sharp_oscillation" and intensity.name == "low_magnitude":
        return False
    return True


def generate_composite_prototypes(
    trend_tier: List[TrendDescriptor] = TREND_TIER,
    rate_tier: List[RateDescriptor] = RATE_TIER,
    intensity_tier: List[IntensityDescriptor] = INTENSITY_TIER,
    apply_physical_constraints: bool = True
) -> List[CompositePrototype]:
    prototypes = []
    for trend in trend_tier:
        for rate in rate_tier:
            for intensity in intensity_tier:
                is_valid = True
                if apply_physical_constraints:
                    is_valid = is_physically_valid(trend, rate, intensity)
                composite_label = f"{trend.name}_{rate.name}_{intensity.name}"
                prototypes.append(CompositePrototype(
                    trend=trend, rate=rate, intensity=intensity,
                    composite_label=composite_label, is_valid=is_valid,
                ))
    return prototypes


def get_valid_prototypes() -> List[CompositePrototype]:
    all_prototypes = generate_composite_prototypes(apply_physical_constraints=True)
    return [p for p in all_prototypes if p.is_valid]


def get_all_prototypes() -> List[CompositePrototype]:
    return generate_composite_prototypes(apply_physical_constraints=True)


def prototype_to_text(proto: CompositePrototype, language: str = "en") -> str:
    if language == "en":
        return f"{proto.trend.label} with {proto.rate.label} at {proto.intensity.label}"
    else:
        return f"{proto.trend.chinese_name}伴随{proto.rate.chinese_name}且{proto.intensity.chinese_name}"


def prototype_to_detailed_text(proto: CompositePrototype, language: str = "en") -> str:
    if language == "en":
        return f"{proto.trend.label} with {proto.rate.label} at {proto.intensity.label}: {proto.trend.description} {proto.rate.description} {proto.intensity.description}"
    else:
        return f"{proto.trend.chinese_name}伴随{proto.rate.chinese_name}且{proto.intensity.chinese_name}：{proto.trend.chinese_desc}{proto.rate.chinese_desc}{proto.intensity.chinese_desc}"


def get_prototype_count() -> Tuple[int, int]:
    all_p = get_all_prototypes()
    valid_p = get_valid_prototypes()
    return len(all_p), len(valid_p)
