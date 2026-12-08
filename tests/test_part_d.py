"""Part D contracts, censoring, frozen reads and deterministic integration."""

import random
from pathlib import Path

import pytest

from src.blackjack_env import play_run, transition, episode_metrics
from src.blackjack_policies import threshold_action, learning_reward, choose_action, action_rng
from src.common import Transition, END
from src.experiment_io import read_log, read_csv, read_json
from src.fixed_experiments import fit_fixed
from src.model_based import ModelBased
from src.part_d import run_config
from src.q_experiments import frozen_evaluate, load_q, train_q, table_fingerprint


@pytest.mark.parametrize("threshold", [17, 20])
def test_threshold_boundaries(threshold):
    for ace in (False, True):
        assert threshold_action((threshold-1, 10, ace), threshold) == 1
        assert threshold_action((threshold, 10, ace), threshold) == 0
        assert threshold_action((threshold+1, 10, ace), threshold) == 0


@pytest.mark.parametrize("terminated,truncated,cutoff,raw,expected", [
    (True,False,False,0,.5), (False,False,False,0,0),
    (False,True,False,0,0), (False,False,True,0,0),
    (True,True,False,0,0), (True,False,False,-1,-1), (True,False,False,1,1),
])
def test_reward_transform(terminated,truncated,cutoff,raw,expected):
    assert learning_reward(raw,terminated,truncated,cutoff,"draw_bonus") == expected
    assert learning_reward(raw,terminated,truncated,cutoff,"standard") == raw


def test_rng_reproducibility_exploration_and_ties():
    a,b=action_rng("x",11),action_rng("x",11)
    seq=[choose_action({},(18,6,False),a,.2) for _ in range(1000)]
    assert seq==[choose_action({},(18,6,False),b,.2) for _ in range(1000)]
    state=(18,6,False)
    rng=random.Random(12)
    exploration=[choose_action({(state,0):1},state,rng,1) for _ in range(10000)]
    assert 4800 < sum(exploration) < 5200
    ties=[choose_action({},state,rng,0) for _ in range(100)]
    assert set(ties)=={0,1}
    class NoExploration:
        def random(self):
            raise AssertionError("epsilon zero must not call random()")
        def choice(self,items):
            return items[-1]
    assert choose_action({},state,NoExploration(),0)==1


class FakeEnv:
    def __init__(self, terminated=False, truncated=False):
        self.terminated,self.truncated=terminated,truncated
        self.seeds=[]
    def reset(self,**kwargs):
        self.seeds.append(kwargs)
        return (16,6,False),{}
    def step(self,action):
        return (17,6,False),0,self.terminated,self.truncated,{}
    def close(self):
        pass


@pytest.mark.parametrize("terminated,truncated", [(True,False),(False,True),(False,False)])
def test_terminal_cutoffs_and_reset_seeding(tmp_path,terminated,truncated):
    fake=FakeEnv(terminated,truncated)
    config=run_config("test","hit_below_20",11,2,"draw_bonus")
    config["action_limit"]=1
    rows=play_run(tmp_path,config,lambda s:1,environment_factory=lambda:fake)
    log=list(read_log(tmp_path/"transitions.jsonl.gz"))
    assert fake.seeds==[{"seed":11},{}]
    assert len(log)==2
    assert (transition(log[0]).next_state==END)==terminated
    assert log[0]["learning_reward"]==(.5 if terminated else 0)
    metrics=episode_metrics(rows)
    assert metrics["draws"]==(2 if terminated else 0)
    assert metrics["excluded_games"]==(0 if terminated else 2)


def test_model_convergence_and_missing_information():
    m=ModelBased()
    m.observe(Transition(1,1,"A",1,"B",0,False))
    m.observe(Transition(1,2,"B",0,END,1,True))
    values,info=m.evaluate_until_converged(["B","A"],{"A":1,"B":0})
    assert values=={"A":1,"B":1}
    assert info["converged"] and info["sweeps"]==3
    values,info=m.evaluate_until_converged(["A","B"],{"A":1,"B":1})
    assert values=={"A":None,"B":None}
    assert not info["converged"] and not info["supported_converged"]
    assert info["unsupported_policy_pairs"]==info["successor_affected"]==1


def test_fixed_checkpoints_and_censored_mc(tmp_path):
    config=run_config("test","hit_below_20",11,4)
    fake=FakeEnv(False,True)
    play_run(tmp_path,config,lambda s:1,environment_factory=lambda:fake)
    fit_fixed(tmp_path,20,[2,4])
    values=read_csv(tmp_path/"checkpoint-2/values.csv")
    s=[r for r in values if r["player_sum"]=="16" and r["dealer_showing"]=="6" and r["usable_ace"]=="False"]
    assert next(r for r in s if r["method"]=="td")["visits"]=="2"
    mc=next(r for r in s if r["method"]=="monte_carlo")
    assert mc["visits"]=="0" and mc["value"]=="" and mc["status"]=="missing"
    successor=next(r for r in values if r["method"]=="td" and r["player_sum"]=="17"
                   and r["dealer_showing"]=="6" and r["usable_ace"]=="False")
    assert successor["visits"]=="0" and successor["value"]=="" and successor["status"]=="missing"
    assert not read_json(tmp_path/"checkpoint-2/model_convergence.json")["converged"]
    assert not (tmp_path/"checkpoint-3").exists()


def test_frozen_training_roundtrip_metrics_and_unknown_states(tmp_path):
    config=run_config("test","q_standard_eps0.2",11,100,"standard",.2)
    train_q(tmp_path/"training",config)
    learner=load_q(tmp_path/"training")
    before=table_fingerprint(learner)
    evaluation=run_config("test",config["policy"],1011,100)
    result=frozen_evaluate(tmp_path/"evaluation",evaluation,learner)
    assert table_fingerprint(learner)==before
    m=result["metrics"]
    assert m["completed_games"]==100
    assert m["mean_raw_reward"]==(m["wins"]-m["losses"])/100
    assert m["mean_draw_bonus_utility"]==(m["wins"]+.5*m["draws"]-m["losses"])/100
    assert sum(int(r["visits"]) for r in read_csv(tmp_path/"training/q_values.csv"))==sum(
        int(r["actions"]) for r in read_csv(tmp_path/"training/episodes.csv"))


def test_short_reproducible_runs(tmp_path):
    config=run_config("test","q_draw_bonus_eps0.2",11,50,"draw_bonus",.2)
    for name in ("a","b"):
        train_q(tmp_path/name,config)
    assert list(read_log(tmp_path/"a/transitions.jsonl.gz"))==list(read_log(tmp_path/"b/transitions.jsonl.gz"))
    assert (tmp_path/"a/q_values.csv").read_bytes()==(tmp_path/"b/q_values.csv").read_bytes()
