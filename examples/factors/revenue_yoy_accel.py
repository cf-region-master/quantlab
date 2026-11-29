def factor(fields):
    """营业收入同比增速变化；需要已接入公告时间对齐的财报面板。"""
    if "revenue_yoy_accel" not in fields:
        raise ValueError("尚未加载财报PIT面板，请先按docs/PERFORMANCE_GROWTH_FACTORS.md准备数据")
    return fields["revenue_yoy_accel"].copy()
