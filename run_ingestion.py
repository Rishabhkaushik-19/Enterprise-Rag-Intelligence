
import json

from app.ingestion.pipeline import ingest_document


if __name__ == "__main__":

    result = ingest_document("app/data/raw/SampleBusinessReport.pdf")

    print("Document:", result["document"].filename)
    print("Document ID:", result["document"].document_id)
    print("Total chunks:", result["total_chunks"])

    for chunk in result["chunks"][:3]:
        print("\n-------------------------")
        print("Chunk ID:", chunk.chunk_id)
        print("Chunk Index:", chunk.chunk_index)
        print("Metadata:", json.dumps(chunk.metadata, indent=2))
        print("Content:", chunk.text[:300])
