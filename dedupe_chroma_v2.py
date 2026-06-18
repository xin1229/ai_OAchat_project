from hashlib import sha256
from pprint import pprint
from app.ai.rag.chromaClient import hand_book_vector_store

col = hand_book_vector_store._collection
print('Fetching all documents from collection...')
# Try to get collection data in a robust way
all_ids = None
all_docs = None
all_metas = None

try:
    res = col.get()
    # documents/metadatas 常见形式为 list-of-lists
    all_docs = res.get('documents', [[]])[0]
    all_metas = res.get('metadatas', [[]])[0]
    if 'ids' in res:
        all_ids = res.get('ids')
    elif isinstance(res.get('ids'), list):
        all_ids = res.get('ids')
except Exception as e:
    print('col.get() failed:', e)

if (not all_docs) or (not isinstance(all_docs, list)):
    try:
        peek = col.peek()
        all_ids = all_ids or peek.get('ids', [])
        # peek may return flat lists
        all_docs = all_docs or peek.get('documents', [])
        all_metas = all_metas or peek.get('metadatas', [])
    except Exception as ex:
        print('Failed to retrieve collection data via peek():', ex)
        raise

if not all_docs:
    print('No documents found in collection.')
    raise SystemExit(0)

# Normalize documents/metadatas to lists
if isinstance(all_docs, list) and all_docs and isinstance(all_docs[0], list):
    all_docs = all_docs[0]
if isinstance(all_metas, list) and all_metas and isinstance(all_metas[0], list):
    all_metas = all_metas[0]

# Ensure ids list length matches docs; if not available, generate placeholder ids
if not all_ids or len(all_ids) != len(all_docs):
    print('IDs not available or length mismatch; generating surrogate ids')
    all_ids = [f'idx_{i}' for i in range(len(all_docs))]

seen = {}
dupe_ids = []
dupe_info = []
for idx, doc_text in enumerate(all_docs):
    h = sha256(doc_text.encode('utf-8')).hexdigest()
    if h in seen:
        dupe_ids.append(all_ids[idx])
        # safe get meta
        meta_val = None
        if isinstance(all_metas, list) and idx < len(all_metas):
            meta_val = all_metas[idx]
        dupe_info.append({'id': all_ids[idx], 'kept_id': seen[h], 'meta': meta_val})
    else:
        seen[h] = all_ids[idx]

print(f"Total chunks: {len(all_ids)}, duplicates found: {len(dupe_ids)}")
if dupe_ids:
    print('Sample duplicates:')
    pprint(dupe_info[:10])
    confirm = input('Delete these duplicates from collection? (y/N): ').strip().lower()
    if confirm == 'y':
        # Only delete real ids (skip generated surrogate ids)
        real_delete_ids = [i for i in dupe_ids if not str(i).startswith('idx_')]
        if real_delete_ids:
            col.delete(ids=real_delete_ids)
            print('Deleted duplicates.')
        else:
            print('No real ids to delete (collection api did not expose ids).')
    else:
        print('Aborted deletion.')
else:
    print('No duplicates found.')
