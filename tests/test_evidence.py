"""Contract checks for target exclusion and the final prediction workflow."""
import json
import subprocess
import sys
from pathlib import Path
import joblib
import numpy as np
import pytest
from kfrank import KFRank, primary_fuzzy_risk
from kfrank.evidence import source_training_rows
from kfrank.fuzzy.ranking import ordinal_ranks, rank_percentile

def pool(width):
    rng=np.random.default_rng(width)
    x=rng.random((180,width),dtype=np.float32)
    source=np.full(180,'source',dtype='<U12');target=np.full(180,'other',dtype='<U12')
    source[:10]='held';target[10:20]='held'
    return {'x':x,'labels':np.arange(180)%2,'source_projects':source,'target_projects':target}

@pytest.fixture(scope='module')
def trained():return KFRank().fit(pool(20),pool(55),'held')

def inputs():
    rng=np.random.default_rng(12)
    return {'file_x':rng.random((2,20),dtype=np.float32),'file_base':np.array([.7,.4]),
        'file_names':np.array(['a.java','b.java']),'line_x':rng.random((12,55),dtype=np.float32),
        'fuzzy_scores':rng.random(12),'line_file_indices':np.repeat([0,1],6),'line_numbers':np.tile(np.arange(1,7),2)}

def test_exclusion_in_both_roles(trained):
    for level in ['file','line']:
        audit=trained.fit_audit[level]
        assert audit['excluded_rows']==20
        assert 'held' not in audit['source_projects']+audit['target_projects']
    p=pool(20);x,y,_=source_training_rows(p,'held',20)
    p['x'][:20]=999;p['labels'][:20]=1
    newx,newy,_=source_training_rows(p,'held',20)
    np.testing.assert_array_equal(x,newx);np.testing.assert_array_equal(y,newy)

def test_no_annotation_input(trained):
    data=inputs();data['labels']=np.zeros(12)
    with pytest.raises(ValueError,match='schema mismatch'):trained.predict(data)

def test_prediction_gate_not_class_anchor(trained):
    result=trained.predict(inputs())
    np.testing.assert_array_equal(result['line_gate'],[True,False])
    assert set(result['line_ranks'][:6])==set(range(1,7))
    assert (result['line_ranks'][6:]==0).all()
    assert np.isnan(result['line_scores'][6:]).all()
    np.testing.assert_array_equal(result['file_decisions'],result['file_class_probabilities']>=.5)

def test_incomplete_eligible_file_rejected(trained):
    data=inputs();data['line_file_indices'][:]=1
    with pytest.raises(ValueError,match='no line inputs'):trained.predict(data)

def test_refined_gate_selects_new_files_and_preserves_shared_ranks(trained, monkeypatch):
    data = inputs()
    monkeypatch.setattr(trained.class_anchor, "predict", lambda x, base: np.array([.51, .50]))
    baseline = trained.predict(data)
    result = trained.predict(data, gate="refined")
    np.testing.assert_array_equal(result["line_gate"], [True, True])
    np.testing.assert_array_equal(result["line_ranks"][:6], baseline["line_ranks"][:6])
    np.testing.assert_array_equal(sorted(result["line_ranks"][6:]), range(1, 7))
    monkeypatch.setattr(trained.class_anchor, "predict", lambda x, base: np.array([.49, .50]))
    result = trained.predict(data, gate="refined")
    np.testing.assert_array_equal(result["line_gate"], [False, True])
    assert not result["line_ranks"][:6].any()
    with pytest.raises(ValueError, match="gate"):
        trained.predict(data, gate="other")
    data["line_file_indices"][:] = 0
    with pytest.raises(ValueError, match="b.java"):
        trained.predict(data, gate="refined")

@pytest.mark.parametrize("gate", ["initial", "refined"])
def test_serialization_and_cli(trained,tmp_path,gate):
    model=tmp_path/'model.joblib';datafile=tmp_path/'inputs.npz';output=tmp_path/'output.npz'
    joblib.dump(trained,model);data=inputs();np.savez(datafile,**data)
    script=Path(__file__).resolve().parents[1]/'scripts/run_kfrank.py'
    options = [] if gate=="initial" else ["--gate",gate]
    subprocess.run([sys.executable,str(script),'predict','--model',str(model),'--inputs',str(datafile),'--output',str(output),*options],check=True,capture_output=True)
    with np.load(output) as z:
        expected=trained.predict(data,gate=gate)
        for key in expected:np.testing.assert_equal(z[key],expected[key])

def test_rule_endpoints_and_empty_rules():
    # No rule fires for b=.5, low neighborhood/complexity, moderate file risk.
    q,a=primary_fuzzy_risk(.5,.5,0,0,0,0,0)
    assert not a.any();assert q==.5
    q,a=primary_fuzzy_risk(1,1,0,0,0,0,0)
    assert a[0]==1;assert q==pytest.approx((.60+.96)/1.60)
    with pytest.raises(ValueError):primary_fuzzy_risk(2,1,0,0,0,0,0)

def test_stable_ties_and_frozen_order():
    np.testing.assert_array_equal(ordinal_ranks([.5,.5,.3]),[1,2,3])
    np.testing.assert_array_equal(rank_percentile([.5,.5,.3]),[1,.5,0])

def test_signed_rule_decomposition():
    from kfrank import rule_contributions
    base = np.array([.78856, .50, .95])
    risk, activation = primary_fuzzy_risk(base, .754, .90, .80, 0, 0, 0)
    effects = rule_contributions(base, activation)
    np.testing.assert_allclose(base + effects.sum(axis=-1), risk)
    assert effects[0, 0] > 0 and effects[0, 1] < 0
    assert rule_contributions(.5, np.zeros(7)).sum() == 0

def test_matched_budget_and_tie_breaks(trained, monkeypatch):
    data = inputs()
    data["file_base"][:] = [.6, .7]
    monkeypatch.setattr(trained.class_anchor, "predict", lambda x, base: np.array([.4, .5]))
    lists = trained.inspection_lists(data, np.ones(12))
    assert all(len(rows) == 3 for rows in lists.values())
    np.testing.assert_array_equal(lists["LineCodeGSeq"], [6, 0, 7])
    assert np.all(lists["refined"] >= 6)
    data["file_base"][:] = .6
    lists = trained.inspection_lists(data, np.ones(12))
    np.testing.assert_array_equal(lists["LineCodeGSeq"], [0, 6, 1])
    data["line_file_indices"][:] = 0
    data["line_file_indices"][-1] = 1
    data["line_numbers"] = np.arange(1, 13)
    lists = trained.inspection_lists(data, np.ones(12))
    assert all(len(rows) == 1 for rows in lists.values())
    np.testing.assert_array_equal(lists["refined"], [11])

def test_config_matches_fitted_model(trained):
    config=json.loads((Path(__file__).resolve().parents[1]/'configs/kfrank_default.json').read_text())
    assert config['method_id']==trained.method_id
    for name,anchor in [('risk',trained.risk_anchor),('class',trained.class_anchor)]:
        assert anchor.c_value==config['file'][name+'_C']
        assert anchor.blend==config['file'][name+'_blend']
        assert anchor.random_state==config['file'][name+'_seed']
    for key in ['learning_rate','max_iter','max_leaf_nodes','min_samples_leaf','l2_regularization','validation_fraction','n_iter_no_change']:
        assert trained.line_anchor.model.get_params()[key]==config['line'][key]
