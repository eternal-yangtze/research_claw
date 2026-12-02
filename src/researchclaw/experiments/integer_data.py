"""Immutable integer datasets: explicit provenance and non-overlapping split content."""
from __future__ import annotations

import random
from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator
from researchclaw.core.artifacts import canonical_hash


class Provenance(BaseModel):
    model_config=ConfigDict(extra='forbid',frozen=True)
    source: str=Field(min_length=5,max_length=2000)
    license: str=Field(min_length=3,max_length=2000)
    citation: str=Field(min_length=3,max_length=4000)
    transformation: str=Field(min_length=3,max_length=4000)
    declaration: str=Field(min_length=3,max_length=4000)


class IntegerRecord(BaseModel):
    model_config=ConfigDict(extra='forbid',frozen=True)
    id: str=Field(min_length=1,max_length=200)
    values: list[Annotated[StrictInt,Field(ge=-(2**31),le=2**31-1)]]=Field(min_length=1,max_length=4096)


class IntegerPacket(BaseModel):
    model_config=ConfigDict(extra='forbid',frozen=True)
    provenance: Provenance
    splits: dict[str,list[IntegerRecord]]

    @model_validator(mode='after')
    def validate_splits(self):
        if set(self.splits)!={'train','validation','test'}:
            raise ValueError('必须提供 train / validation / test 三个切分')
        ids,contents={},{}
        total=0
        for split,rows in self.splits.items():
            if not 2<=len(rows)<=64:
                raise ValueError('每个切分需 2–64 条记录')
            for row in rows:
                if not row.id.strip() or row.id in ids:
                    raise ValueError('记录 ID 必须非空且在三个切分中唯一')
                ids[row.id]=split
                digest=canonical_hash(row.values)
                if digest in contents and contents[digest]!=split:
                    raise ValueError('不同切分含相同内容；更换 ID 不能绕过数据泄漏检查')
                contents[digest]=split
                total+=len(row.values)
        if total>262144:
            raise ValueError('本地整数 Runner 每个数据版本最多接收 262144 个整数')
        for value in self.provenance.model_dump().values():
            if not value.strip():
                raise ValueError('来源、许可、引用、转换和使用声明不能为空白')
        return self

    def samples(self,split):
        return [row.values for row in self.splits[split]]

    def manifest(self):
        return dict(content_hash=canonical_hash(self.model_dump()),provenance=self.provenance.model_dump(),
                    split_hashes={split:canonical_hash([row.model_dump() for row in rows]) for split,rows in self.splits.items()},
                    counts={split:len(rows) for split,rows in self.splits.items()},
                    declaration_status='source_declaration_retained_not_independent_legal_review')


def digits_packet():
    """Small fixed subset of real UCI images; never masquerades as official ML splits."""
    from sklearn.datasets import load_digits
    import sklearn
    loaded=load_digits()
    indices=list(range(len(loaded.data)))
    random.Random(1732).shuffle(indices)
    unique,set_hashes=[],set()
    for index in indices:
        values=[int(value) for value in loaded.data[index]]
        digest=canonical_hash(values)
        if digest in set_hashes:
            continue
        set_hashes.add(digest)
        unique.append(dict(id='sklearn-digits-'+str(index),values=values))
        if len(unique)==192:
            break
    return IntegerPacket(provenance=Provenance(
        source='https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits',
        license='UCI dataset page: CC BY 4.0; retain author attribution',
        citation='Alpaydin, E. and Kaynak, C. (1998), Optical Recognition of Handwritten Digits, DOI:10.24432/C50P49',
        transformation=f'scikit-learn {sklearn.__version__} load_digits (1797-row original test subset); row-major 8x8 integer pixels; deduplicate values; fixed shuffle seed 1732; first 192 unique rows, 64 per new split; labels not used',
        declaration='Only lossless representation compression on this fixed subset. New compression splits are NOT official classification train/test splits; no classification or writer-generalization claims.'),
        splits={name:unique[i*64:(i+1)*64] for i,name in enumerate(('train','validation','test'))})
