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
        "ADNIMERGE 데이터 파일을 찾을 수 없습니다. "
        "data 폴더에 원본 데이터를 배치하세요."
    )

df = pd.read_csv(src_path, low_memory=False)

# 3. 필수 컬럼 확인
required_cols = ["PTID", "VISCODE"]
missing = [c for c in required_cols if c not in df.columns]

if missing:
    raise ValueError(f"필수 컬럼 누락: {missing}")

# 4. 검사 날짜 변환
if "EXAMDATE" in df.columns:
    df["EXAMDATE"] = pd.to_datetime(
        df["EXAMDATE"], errors="coerce"
    )
else:
    df["EXAMDATE"] = pd.NaT

# 5. WholeBrain 컬럼명 표준화
if "Whole brain" in df.columns and "WholeBrain" not in df.columns:
    df = df.rename(columns={"Whole brain": "WholeBrain"})

# 6. 방문 코드 및 피험자 ID 정규화
df["VISCODE"] = df["VISCODE"].astype("string").str.strip().str.lower()
df["PTID"] = df["PTID"].astype("string").str.strip().str.upper()

# 7. 전처리 대상 데이터
use = df.copy()

# 8. 해마 및 전체 뇌 부피 컬럼 검증
cond_cols = ["Hippocampus", "WholeBrain"]
missing_cond = [c for c in cond_cols if c not in use.columns]

if missing_cond:
    raise ValueError(f"조건 컬럼 누락: {missing_cond}")

# 9. 수치형 변환 및 결측 제거
for col in cond_cols:
    use[col] = pd.to_numeric(use[col], errors="coerce")

use = use.dropna(subset=cond_cols).copy()

# 10. 처리 결과 확인
print("전처리 완료")
print(f"원본 데이터 수: {len(df)}")
print(f"전처리 후 데이터 수: {len(use)}")
print(f"제거된 데이터 수: {len(df) - len(use)}")
