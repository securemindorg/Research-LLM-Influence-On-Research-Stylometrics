from huggingface_hub import snapshot_download

USER_AGENT = (
    "UticaUniv-CitationStudy/1.0 "
    "(Utica University researcher; mailto:jswhite@utica.edu)"
)

REPO_ID = "laion/CS-Arxiv-PDFs-08-25"
LOCAL_DIR = "/run/media/user/backup1/Stylometrics Study 2/Datasets/CS-Arxiv-PDFs-08-25"

PATTERNS = [
    "data/*",
    #"data/0000004*",
    #"data/00000047*",
    #"data/00000048*",
    #"data/00000049*",
    #"data/00000050*",
    #"data/00000051*",
    #"data/00000052*",
    #"data/00000053*",
    #"data/00000054*",
    #"data/00000055*",
    #"data/00000056*",
    #"data/00000057*",
    #"data/00000058*",
    #"data/00000059*",
    #"data/00000060*",
    #"data/00000061*",
    #"data/00000062*",
    #"data/00000063*",
    #"data/00000064*",
    #"data/00000065*",
    #"data/00000066*",
    #"data/00000067*",
    #"data/00000068*",
    #"data/00000069*",
    #"data/00000070*",
    #"data/00000071*",
    #"data/00000072*",
    #"data/00000073*",
    #"data/00000074*",
    #"data/00000075*",
    #"data/00000076*",
    #"data/00000077*",
    #"data/00000078*",
    #"data/00000079*",
    #"data/0000008*",
]

# Option A: Download the ENTIRE dataset repository
snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir=LOCAL_DIR,
    allow_patterns=PATTERNS,
)

# Option B: Download ONLY files under `data/` (uncomment and use instead if desired)
#snapshot_download(
#     repo_id=REPO_ID,
#     repo_type="dataset",
#     local_dir=LOCAL_DIR,
#     allow_patterns="data/*",
# )
