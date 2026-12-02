import pytest

from researchclaw.knowledge.cpu_models import CPUEmbedding,token_length


class Encoded:
    def __init__(self,size):self.ids=list(range(size))


class Backend:
    def __init__(self,size):self.size=size;self.calls=[]
    def encode(self,text,add_special_tokens):
        self.calls.append((text,add_special_tokens));return Encoded(self.size)


class Tokenizer:
    def __init__(self,size):self.backend_tokenizer=Backend(size)
    def encode(self,*args,**kwargs):raise AssertionError('warning-prone Transformers encode must not run')


class Model:
    max_seq_length=512
    def __init__(self,size):self.tokenizer=Tokenizer(size);self.encoded=False
    def encode(self,*args,**kwargs):self.encoded=True;return [[0.1,0.2]]


def test_token_length_uses_backend_without_transformers_limit_warning():
    tokenizer=Tokenizer(513)
    assert token_length(tokenizer,'long query')==513
    assert tokenizer.backend_tokenizer.calls==[('long query',True)]


def test_cpu_embedding_fails_closed_before_model_encoding():
    embedding=CPUEmbedding('fake','fake');model=Model(513);embedding._model=model
    with pytest.raises(ValueError,match='exceeds model limit'):
        embedding.encode(['long query'])
    assert not model.encoded


def test_legacy_retriever_honors_explicit_local_cpu_profile(monkeypatch):
    from researchclaw.knowledge.retrieval import HybridRetriever
    from researchclaw.knowledge import neural_models
    embedding, reranker = object(), object()
    observed = []
    def factory(name, revision):
        observed.append((name, revision))
        return embedding, reranker
    monkeypatch.setenv('RESEARCHCLAW_RETRIEVAL_BACKEND', 'neural')
    monkeypatch.setenv('RESEARCHCLAW_NEURAL_BACKEND', 'local_cpu')
    monkeypatch.delenv('RESEARCHCLAW_EMBEDDING_MODEL', raising=False)
    monkeypatch.delenv('RESEARCHCLAW_EMBEDDING_REVISION', raising=False)
    monkeypatch.setattr(neural_models, 'retrieval_models', factory)
    retriever = HybridRetriever(object(), vector_backend=object())
    assert retriever.embedding is embedding and retriever.reranker is reranker
    assert observed[0][0] == 'BAAI/bge-small-en-v1.5'
