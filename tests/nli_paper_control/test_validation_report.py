import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.nli_paper_control.model import make_pair
from experiments.nli_paper_control.validation_report import (
    execution_trace,
    render_html,
    select_examples,
)
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash
from tests.nli_paper_control.test_gumbel import SCHEDULE
from tests.nli_paper_control.test_model import config


def test_trace_records_soft_states_and_matches_every_real_prefix():
    torch.manual_seed(47)
    _, consumer = make_pair(replace(config('relaxed'), sample_relaxed=True), SCHEDULE)
    consumer.eval(); before = module_hash(consumer)
    x = torch.randint(1, 12, (3, 6)); values = torch.randn(2, 7).softmax(-1)
    states, logits, pred = execution_trace(consumer, x, values)
    assert states.shape == (3, 3, 6, 12) and logits.shape == (2, 3, 6, 12)
    assert ((states[1:] > 0) & (states[1:] < 1)).any()
    for stop in (1, 2):
        v = values[:stop][None].expand(3, -1, -1)
        p = Program(v, torch.ones(v.shape[:2], dtype=torch.bool), 'relaxed')
        with torch.no_grad():
            expected = consumer(x, p).numpy()
        np.testing.assert_allclose(np.log(np.maximum(states[stop],1e-9)), expected, atol=1e-6)
    assert np.array_equal(pred,states[-1].argmax(-1))
    assert before == module_hash(consumer) and not consumer.readout._forward_hooks
    consumer.train()
    with pytest.raises(ValueError,match='deterministic'):
        execution_trace(consumer,x,values)


def test_trace_exception_removes_hook():
    from unittest.mock import patch
    _, consumer = make_pair(config()); consumer.eval()
    with patch.object(consumer,'forward',side_effect=RuntimeError('test failure')), pytest.raises(RuntimeError):
        execution_trace(consumer,torch.ones(1,6,dtype=torch.long),torch.randn(2,7).softmax(-1))
    assert not consumer.readout._forward_hooks


def test_report_selection_and_embedded_json_are_safe_and_reproducible():
    catalogue=[{'id':i,'witness':[op],'minimum_depth':1} for i,op in enumerate(['R1','R3','V','I1','I3'])]
    labels=np.tile(np.arange(5),20)
    a=select_examples(labels,catalogue,77)
    assert a==select_examples(labels,catalogue,77) and len({r['index'] for r in a})==5
    assert [labels[r['index']] for r in a]==list(range(5))
    template=Path('experiments/nli_paper_control/validation_report.html').read_text()
    payload={'injection':'</script><script>throw 1</script>'}
    html=render_html(payload,template)
    raw=html.split('<script id="report-data" type="application/json">',1)[1].split('</script>',1)[0]
    assert json.loads(raw)==payload and '</script>' not in raw
