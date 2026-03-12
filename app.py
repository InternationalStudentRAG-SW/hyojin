import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

PDF_PATH = "data/visa_guide.pdf"
CHROMA_PATH = "chroma_db"


def clean_text(text: str) -> str:
    """
    PDF에서 뽑힌 지저분한 텍스트를 조금 정리하는 함수
    """
    # URL 제거
    text = re.sub(r"https?://\S+", " ", text)

    # 날짜/시간 관련 패턴 제거 예: 26. 3. 9. 오전 9:29
    text = re.sub(r"\d{2}\.\s*\d{1,2}\.\s*\d{1,2}\.\s*(오전|오후)?\s*\d{1,2}:\d{2}", " ", text)

    # 페이지 표시 제거 예: 1/7, 2/7
    text = re.sub(r"\b\d+\s*/\s*\d+\b", " ", text)

    # 동아대학교 한림생활관 > 사생모집 > 생활관안내 같은 breadcrumb 줄 제거
    text = re.sub(r".*한림생활관.*사생모집.*생활관안내.*", " ", text)

    # 너무 많은 공백 줄이기
    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def clean_documents(documents):
    cleaned_docs = []

    for doc in documents:
        cleaned = clean_text(doc.page_content)

        # 너무 짧은 텍스트는 버리기
        if len(cleaned) < 20:
            continue

        cleaned_docs.append(
            Document(
                page_content=cleaned,
                metadata=doc.metadata
            )
        )

    return cleaned_docs


# 1) PDF 불러오기
print("PDF를 불러오는 중...")
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()
print(f"페이지 단위 문서 수: {len(documents)}")

# 2) 전처리
print("텍스트 정리 중...")
cleaned_docs = clean_documents(documents)
print(f"정리 후 문서 수: {len(cleaned_docs)}")

# 3) 텍스트 자르기
print("텍스트를 chunk로 나누는 중...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " ", ""]
)

split_docs = text_splitter.split_documents(cleaned_docs)
print(f"총 chunk 수: {len(split_docs)}")

# 4) 무료 로컬 임베딩 모델 준비
print("임베딩 모델 준비 중...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 5) Chroma DB 저장
print("Chroma DB에 저장 중...")
vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    persist_directory=CHROMA_PATH
)
print("저장 완료!")

# 6) 검색 테스트
while True:
    query = input("\n질문을 입력하세요 (종료: exit): ")

    if query.lower() == "exit":
        print("종료합니다.")
        break

    results = vectorstore.similarity_search_with_score(query, k=5)

    print("\n[검색 결과]\n")
    for i, (doc, score) in enumerate(results, start=1):
        page = doc.metadata.get("page", "알 수 없음")
        content = doc.page_content[:400]

        print(f"--- 결과 {i} / page {page} / score {score:.4f} ---")
        print(content)
        print()