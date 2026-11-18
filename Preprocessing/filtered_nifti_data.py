
import re
from pathlib import Path

import pandas as pd

# 1. 프로젝트 경로 설정
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw_nifti"
MD = ROOT / "metadata"

MD.mkdir(parents=True, exist_ok=True)

# 2. PTID 추출 패턴
PTID_PATTERNS = [
    (re.compile(r"(\d{3})[_\-\s]?S[_\-\s]?(\d{4,5})", re.I), "forward"),
    (re.compile(r"S[_\-\s]?(\d{4,5})[_\-\s]?(\d{3})", re.I), "reverse"),
]


def norm_ptid(site_id, subject_id):
    return f"{str(site_id).zfill(3)}_S_{str(subject_id).zfill(4)}"


def extract_ptid(text):
    """파일명이나 디렉터리명에서 ADNI PTID를 추출합니다."""
    for pattern, direction in PTID_PATTERNS:
        match = pattern.search(str(text))

        if match:
            if direction == "reverse":
                return norm_ptid(match.group(2), match.group(1))

            return norm_ptid(match.group(1), match.group(2))

    return None


# 3. 입력 폴더 확인
if not RAW.is_dir():
    raise FileNotFoundError(
        "raw_nifti 폴더가 없습니다. MRI 데이터 경로를 확인하세요."
    )

# 4. NIfTI 파일 목록 생성
rows = []

for path in sorted(RAW.rglob("*.nii.gz")):
    ptid = extract_ptid(path.name)

    if ptid is None:
        ptid = extract_ptid(str(path.parent))

    if ptid is None:
        continue

    rows.append({
        "path": path.relative_to(ROOT).as_posix(),
        "filename": path.name,
        "PTID": ptid,
    })

filemap = pd.DataFrame(
    rows, columns=["path", "filename", "PTID"]
)

if filemap.empty:
    raise ValueError("PTID를 추출할 수 있는 NIfTI 파일이 없습니다.")

filemap = filemap.drop_duplicates(
    subset=["path"]
).reset_index(drop=True)

filemap.to_csv(MD / "filemap.csv", index=False)

print(f"filemap.csv 생성 완료: {len(filemap)}개 파일")


# 5. 분류 라벨 데이터 불러오기
cls_path = MD / "cls.csv"

if not cls_path.exists():
    raise FileNotFoundError(
        "cls.csv 파일이 없습니다. 라벨 데이터 경로를 확인하세요."
    )

cls = pd.read_csv(cls_path)

required_cols = {"PTID", "label"}
missing_cols = required_cols - set(cls.columns)

if missing_cols:
    raise ValueError(f"필수 컬럼 누락: {sorted(missing_cols)}")

# 6. PTID 정규화
cls["PTID"] = cls["PTID"].astype("string").str.strip().str.upper()

# 7. MRI 파일과 라벨 데이터 연결
merged_df = filemap.merge(
    cls[["PTID", "label"]],
    on="PTID",
    how="inner",
    validate="many_to_many"
)

# 8. 피험자별 첫 번째 파일 선택
# 경로 기준 정렬이며, 최신 검사나 baseline 선택 기준은 아닙니다.
train_index = (
    merged_df.sort_values("path")
    .drop_duplicates(subset=["PTID"], keep="first")
    [["path", "PTID", "label"]]
    .reset_index(drop=True)
)

# 9. 결과 저장
train_index.to_csv(
    MD / "train_index.csv",
    index=False
)

print("train_index.csv 생성 완료")
print(f"라벨 데이터 피험자 수: {cls['PTID'].nunique()}")
print(f"매칭된 피험자 수: {len(train_index)}")
