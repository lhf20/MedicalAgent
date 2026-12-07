"""Domain vocabulary used by deterministic context resolution."""

METRIC_REFERENCES = ("这个指标", "该指标", "刚才的指标", "上述指标")
LESION_REFERENCES = ("这个病灶", "该病灶", "刚才的病灶", "上述病灶")
STUDY_REFERENCES = ("刚才那个检查", "上一个检查", "这个检查", "该检查")

FACT_METRIC_KEYWORDS = ("suvmax", "suv", "volume", "体积")
FACT_QUESTION_WORDS = ("多少", "数值", "结果")
EXPLICIT_STUDY_PREFIX = "petct-demo-"

METRIC_SUFFIX = "指标"
LESION_SUFFIX = "病灶"
