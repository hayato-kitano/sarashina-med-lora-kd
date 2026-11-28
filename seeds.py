"""質問生成用のシード（診療科 × カテゴリ × 質問者）を作る。"""
import random

# カテゴリ: (キー, 表示名, 5,000件中の配分, 質問生成の指示)
CATEGORIES = [
    ("disease", "疾患の解説", 1000,
     "特定の病気について、病態・原因・症状・検査・治療の概要を尋ねる質問"),
    ("symptom", "症状相談と受診の目安", 900,
     "自分や家族の症状について、考えられる原因や受診すべき診療科、緊急度を尋ねる相談"),
    ("drug", "薬剤", 800,
     "薬の作用・副作用・飲み合わせ・使用上の注意を尋ねる質問（具体的な薬剤名を含めてよい）"),
    ("test", "検査と検査値", 600,
     "検査の目的や流れ、健康診断や血液検査の値の読み方を尋ねる質問"),
    ("prevention", "予防・生活習慣", 600,
     "予防接種、生活習慣病の予防、感染対策、食事・運動・睡眠などを尋ねる質問"),
    ("system", "日本の医療制度", 300,
     "高額療養費制度、紹介状、かかりつけ医、介護保険など日本の医療・保険制度を尋ねる質問"),
    ("exam", "国試形式の選択問題", 800,
     "日本の医師国家試験の形式に似た、新しく作った5択問題。問題文の後に a〜e の選択肢を各行に並べる。"
     "正答は1つ。実在の過去問をそのまま写さないこと"),
]

DEPARTMENTS = [
    "循環器内科", "呼吸器内科", "消化器内科", "腎臓内科", "内分泌・代謝内科", "血液内科",
    "神経内科", "感染症科", "膠原病・リウマチ科", "小児科", "産婦人科", "精神科",
    "皮膚科", "眼科", "耳鼻咽喉科", "整形外科", "泌尿器科", "消化器外科",
    "脳神経外科", "救急科", "麻酔科・ペインクリニック", "放射線科", "老年医学",
    "腫瘍内科", "歯科口腔外科",
]

PERSONAS = {
    "patient": "一般の患者本人（専門用語は少なめ）",
    "family": "患者の家族（子どもや高齢の親を心配している）",
    "student": "医学生（専門用語を使ってよい）",
    "nurse": "看護師（臨床現場での疑問）",
}


def category_targets(n_target):
    """全体件数に合わせてカテゴリ配分を比例縮小する。"""
    total = sum(c[2] for c in CATEGORIES)
    targets = {c[0]: max(1, round(n_target * c[2] / total)) for c in CATEGORIES}
    return targets


def build_seeds(n_questions, per_call=5, seed=42):
    """n_questions 件の質問を作るためのシード（1シード= per_call 問）を返す。"""
    rng = random.Random(seed)
    targets = category_targets(n_questions)
    seeds = []
    for key, name, _, instruction in CATEGORIES:
        n_calls = -(-targets[key] // per_call)  # 切り上げ
        for i in range(n_calls):
            persona = "student" if key == "exam" else rng.choice(list(PERSONAS))
            if key == "system":
                dept = "医療制度全般"
            else:
                dept = rng.choice(DEPARTMENTS)
            seeds.append({
                "seed_id": f"{key}-{i:05d}",
                "category": key,
                "category_name": name,
                "instruction": instruction,
                "department": dept,
                "persona": persona,
                "persona_desc": PERSONAS[persona],
                "n": per_call,
            })
    rng.shuffle(seeds)
    return seeds
