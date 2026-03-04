from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import redis
import json
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

app = FastAPI(title="Lab2 App")

# Redis
r = redis.Redis(host="redis-master", port=6379, decode_responses=True)

# Qdrant
qdrant = QdrantClient(host="qdrant", port=6333)

COLLECTION_NAME = "items"
VECTOR_SIZE = 4


def ensure_collection():
    collections = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION_NAME not in collections:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


@app.on_event("startup")
def startup():
    try:
        ensure_collection()
    except Exception as e:
        print(f"Warning: could not connect to Qdrant on startup: {e}")


class Item(BaseModel):
    text: str
    vector: list[float]


class SearchRequest(BaseModel):
    vector: list[float]
    limit: Optional[int] = 5


@app.get("/health")
def health():
    try:
        r.ping()
        redis_ok = True
    except Exception:
        redis_ok = False

    try:
        qdrant.get_collections()
        qdrant_ok = True
    except Exception:
        qdrant_ok = False

    return {
        "status": "ok" if redis_ok and qdrant_ok else "degraded",
        "redis": "ok" if redis_ok else "error",
        "qdrant": "ok" if qdrant_ok else "error",
    }


@app.post("/items")
def add_item(item: Item):
    item_id = str(uuid.uuid4())

    r.set(f"item:{item_id}", json.dumps({"text": item.text}))

    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=[PointStruct(id=item_id, vector=item.vector, payload={"text": item.text})],
    )

    return {"id": item_id, "status": "created"}


@app.get("/items/{item_id}")
def get_item(item_id: str):
    cached = r.get(f"item:{item_id}")
    if cached:
        return {"id": item_id, "source": "cache", **json.loads(cached)}
    raise HTTPException(status_code=404, detail="Item not found")


@app.post("/search")
def search(req: SearchRequest):
    results = qdrant.search(
        collection_name=COLLECTION_NAME,
        query_vector=req.vector,
        limit=req.limit,
    )
    return [{"id": str(r.id), "score": r.score, "text": r.payload.get("text")} for r in results]

