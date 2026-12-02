import hashlib
import json
from researchclaw.papers.library_first import resolve_inventory_source


def test_moved_source_is_reused_only_after_hash_check(tmp_path):
    library=tmp_path/'moved'; library.mkdir()
    pdf=library/'Plato.pdf'; pdf.write_bytes(b'original paper')
    inventory=tmp_path/'inventory.json'
    inventory.write_text(json.dumps([dict(title='Plato',paper_id='rag_original',file_path=str(tmp_path/'old'/'Plato.pdf'),content_hash=hashlib.sha256(pdf.read_bytes()).hexdigest())]))
    result=resolve_inventory_source(inventory,'plato',[library])
    assert result['status']=='verified_local'
    assert result['paper_id']=='rag_original'
    pdf.write_bytes(b'different edition')
    assert resolve_inventory_source(inventory,'Plato',[library])['status']=='missing_or_unverified'
