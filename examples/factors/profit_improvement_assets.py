def factor(fields):
    """归母净利润同比改善/去年同期总资产；需要已接入公告时间对齐的财报面板。"""
    if "profit_improvement_assets" not in fields:
        raise ValueError("尚未加载财报PIT面板，请先按docs/PERFORMANCE_GROWTH_FACTORS.md准备数据")
    return fields["profit_improvement_assets"].copy()
