
import pandas as pd
from pathlib import Path

# 1. 프로젝트 경로 설정
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LABEL_DIR = ROOT / "metadata"

LABEL_DIR.mkdir(parents=True, exist_ok=True)

# 2. ADNIMERGE 데이터 불러오기
src_path = DATA_DIR / "ADNIMERGE_23Sep2025.csv"

if not src_path.exists():
    raise FileNotFoundError(
        "ADNIMERGE 파일을 찾을 수 없습니다."
    )

df = pd.read_csv(src_path, low_memory=False)

# 3. 필수 컬럼 확인
required_cols = ["PTID", "VISCODE", "DX_bl"]
missing = [c for c in required_cols if c not in df.columns]

if missing:
    raise ValueError(f"필수 컬럼 누락: {missing}")

# 4. 컬럼 정규화
df["PTID"] = df["PTID"].astype("string").str.strip().str.upper()
df["VISCODE"] = df["VISCODE"].astype("string").str.strip().str.lower()
df["DX_bl"] = df["DX_bl"].astype("string").str.strip().str.upper()

if "EXAMDATE" in df.columns:
    df["EXAMDATE"] = pd.to_datetime(
        df["EXAMDATE"], errors="coerce"
    )
else:
    df["EXAMDATE"] = pd.NaT

# 5. CN / AD 데이터 필터링
use = df[df["DX_bl"].isin(["CN", "AD"])].copy()

label_map = {
    "CN": 0,
    "AD": 1
}

use["label"] = use["DX_bl"].map(label_map)

# 6. 방문 시점 우선순위 설정
# bl → m00 → 기타 방문
BL_SET = {"bl"}
SC_SET = {"m00"}

use["prio"] = 2
use.loc[use["VISCODE"].isin(SC_SET), "prio"] = 1
use.loc[use["VISCODE"].isin(BL_SET), "prio"] = 0

# 7. 피험자별 우선 방문 선택
use = use.sort_values(
    ["PTID", "prio", "EXAMDATE"],
    ascending=[True, True, True],
    kind="stable",
    na_position="last"
)

chosen = (
    use.drop_duplicates(subset=["PTID"], keep="first")
    .copy()
    .reset_index(drop=True)
)

# 8. 최종 라벨 저장
cls_save = chosen[["PTID", "label"]].copy()

out_path = LABEL_DIR / "cls.csv"
cls_save.to_csv(out_path, index=False)

# 9. 처리 결과 출력
print("[라벨링 완료]")
print(f"전체 피험자 수: {df['PTID'].nunique()}")
print(f"선택된 피험자 수: {len(chosen)}")

print("\n라벨 분포:")
print(chosen["label"].value_counts().sort_index())

print("\n선택된 VISCODE 분포:")
print(chosen["VISCODE"].value_counts())

# 10. 해마 및 전체 뇌 부피 통계
cond_cols = ["Hippocampus", "WholeBrain"]

if "Whole brain" in chosen.columns and "WholeBrain" not in chosen.columns:
    chosen = chosen.rename(
        columns={"Whole brain": "WholeBrain"}
    )

if all(col in chosen.columns for col in cond_cols):
    for col in cond_cols:
        chosen[col] = pd.to_numeric(
            chosen[col], errors="coerce"
        )

    print("\n주요 특징 통계:")
    print(chosen[cond_cols].describe().T)
else:
    print("\n해마/전체 뇌 부피 컬럼이 없어 통계를 생략합니다.")
