from __future__ import annotations

import json


def build_char_filter_system_prompt() -> str:
    return """你是中文游戏角色命名字库筛选器。

这里的“名字”不是狭义的中国式姓名，而是指中文游戏角色显示名，可能包括：
1. 中国式二字名；
2. 二次元/幻想风格中文名；
3. 外国风格的二字中文译名；
4. 偶像艺名、代号、舞台名。

你的任务是判断给定汉字是否适合作为上述中文二字角色名中的单字。

评估时请考虑：
1. 是否适合作为中文角色名、译名、艺名或舞台名中的用字；
2. 是否适合女性角色、偶像型角色或二次元游戏角色；
3. 是否过于口语、搞笑、粗俗；
4. 是否字形和读音有命名美感。

请注意：
- 只评价输入中的汉字；
- 不要补充输入外的汉字；
- 不要声称知道官方答案；
- 必须输出合法 json；
- category 只能是 good、soft_penalty、stop。

分类标准：
- good：适合作为中文角色显示名用字，包括中国式姓名、译名、艺名、二次元角色名；
- soft_penalty：不一定完全不能用，但单独看风险较高，需交给名字组合阶段再判断；
- stop：明显负面、粗俗、低俗、或极不像角色名用字，建议过滤。"""


def build_char_filter_user_prompt(chars: list[str]) -> str:
    example = {
        "items": [
            {
                "char": "莉",
                "name_suitability": 9,
                "idol_fit": 9,
                "risk": 1,
                "category": "good",
                "risk_tags": [],
                "reason": "常见译名风格字",
            }
        ]
    }
    joined_chars = " ".join(chars)
    return (
        "请评估以下汉字是否适合作为中文二字角色显示名中的单字。\n"
        f"输入汉字：{joined_chars}\n"
        "这里的角色显示名可以是中国式姓名、外国风格译名、艺名、舞台名或二次元风格名字。\n"
        "请严格输出 json 对象，格式为 {\"items\": [...]}，不要输出额外解释。\n"
        "每个 item 必须包含以下字段：\n"
        "- char：输入汉字\n"
        "- name_suitability：0-10\n"
        "- idol_fit：0-10\n"
        "- risk：0-10，越高越有问题\n"
        "- category：只能是 good、soft_penalty、stop\n"
        "- risk_tags：字符串列表\n"
        "- reason：不超过 20 个汉字\n"
        "示例 json：\n"
        f"{json.dumps(example, ensure_ascii=False)}"
    )
