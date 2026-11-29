import hashlib
import json


def content_hash(embedding_text, embedding_profile):
    payload = json.dumps(
        {"embedding_text": embedding_text, "embedding_profile": embedding_profile},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()
