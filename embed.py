import os
import sys
import glob

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from typing import (
    List
)

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_core.documents.base import Document
from langchain_text_splitters import TokenTextSplitter
from langchain.vectorstores import VectorStore

from embedding_model import (
    DB_NAME,
    EMBEDDINGS
)


def create_docs(doc_paths):
    docs = []
    splitter = TokenTextSplitter(chunk_size=200, chunk_overlap=0)
    for doc_path in doc_paths:
        print(f'    Processing {os.path.basename(doc_path)}...')
        loader = UnstructuredPDFLoader(doc_path)
        unstructured_doc = loader.load()[0]
        metadata = {
            'source': doc_path,
            'file_id': os.path.basename(doc_path)[:-4],
            'category': doc_path.split('/')[-2]
        }
        docs.append(Document(
            page_content=unstructured_doc.page_content,
            metadata=metadata
            ))
        
    # docs = splitter.split_documents(docs)
    for idx, doc in enumerate(docs):
        doc.metadata['idx'] = idx
    return docs

def get_files(roothpath, folders):
    filepaths = []
    for folder_name in folders:
        folder_path = '/'.join((roothpath, folder_name))+'/'
        list_files = list(sorted(glob.glob(folder_path+'*.pdf')))
        filepaths.extend(list_files)
    return filepaths

def get_file_id_and_cat(db):
    db_dict = db.docstore._dict
    return [(doc.metadata['file_id'], doc.metadata['category']) for _, doc in db_dict.items()]

def add_only_new_docs(old_db: VectorStore, new_db: VectorStore):
    old_files = get_file_id_and_cat(old_db)
    new_files = get_file_id_and_cat(new_db)
    to_delete_idx_filter = [elt for elt in new_files if elt in old_files]
    to_delete = [i for i, (_, doc) in enumerate(new_db.docstore._dict.items()) if (doc.metadata['file_id'], doc.metadata['category']) in to_delete_idx_filter]
    docstore_id_to_delete = [new_db.index_to_docstore_id[i] for i in to_delete]
    if len(docstore_id_to_delete) > 0 :
        new_db.delete(docstore_id_to_delete)
    old_db.merge_from(new_db)
    return old_db

def save_db(docs: List[Document], db_name:str = 'faiss_db'):
    if len(docs)>0:
        if not os.path.isdir(db_name):
            print('[SAVE]Create db...')
            db = FAISS.from_documents(docs, EMBEDDINGS)
        else:
            print('[SAVE]Merge to old db...')
            new_db = FAISS.from_documents(docs, EMBEDDINGS)
            old_db = FAISS.load_local(db_name, EMBEDDINGS, allow_dangerous_deserialization=True)
            db = add_only_new_docs(
                old_db=old_db,
                new_db=new_db
            )
        db.save_local(db_name)
    else:
        pass

def keep_new_files_only(files, db_name:str = 'faiss_db'):
    if os.path.isdir(db_name):
        db = FAISS.load_local(db_name, EMBEDDINGS, allow_dangerous_deserialization=True)
        db_files = [doc.metadata['source'] for _, doc in db.docstore._dict.items()]
        files_to_keep = [file for file in files if file not in db_files]
        return files_to_keep
    else:
        return files

def embed():
    rootpath = '/Users/vincent/Documents/IA/ML/Python/pre_sort/archive/data/data'
    folders = [folder.split('/')[-2] for folder in list(sorted(glob.glob(rootpath+'/*/')))]
    folders = ['CHEF']
    for folder in folders:
        print(f'[INFO]Processing {folder}...')
        list_files = get_files(
            roothpath=rootpath,
            folders=[folder]
        )
        list_files = keep_new_files_only(list_files)
        docs = create_docs(list_files)
        save_db(docs=docs)

if __name__ == '__main__':
    embed()