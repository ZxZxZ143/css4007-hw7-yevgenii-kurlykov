"""Independent saved-data audit. Does not import or call any learning class."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import random
import statistics

from .experiment_io import episodes, read_csv, read_json, write_json, state_from, digest


def close(a,b):
    if a in (None, "") or b in (None, ""):
        assert a in (None, "") and b in (None, ""), (a,b)
    else:
        assert math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b))<=1e-12, (a,b)


def flag(value):
    return str(value).lower()=="true"


def independent_metrics(rows):
    n=sum(r["outcome"]!="excluded" for r in rows)
    w,l,d=[sum(r["outcome"]==v for r in rows) for v in ("win","loss","draw")]
    return dict(requested_games=len(rows),completed_games=n,wins=w,losses=l,draws=d,
                truncated_games=sum(flag(r["truncated"]) for r in rows),
                safety_cutoffs=sum(flag(r["safety_cutoff"]) for r in rows),excluded_games=len(rows)-n,
                win_rate=w/n if n else None,loss_rate=l/n if n else None,draw_rate=d/n if n else None,
                mean_raw_reward=(w-l)/n if n else None,
                mean_draw_bonus_utility=(w+.5*d-l)/n if n else None)


def model_solution(counts,rewards,pair_counts,states,threshold):
    # Separate sparse Bellman implementation, using only observed triples.
    adjacent=defaultdict(list)
    for (s,a,n),count in counts.items():
        if a==int(s[0]<threshold):
            adjacent[s].append((n,count/pair_counts[s,a],rewards[s,a,n]/count))
    unknown={s for s in states if (s,int(s[0]<threshold)) not in pair_counts}
    while True:
        expanded=unknown|{s for s in states if any(n in unknown for n,_,_ in adjacent[s] if n!="END")}
        if expanded==unknown:
            break
        unknown=expanded
    values={s:None if s in unknown else 0.0 for s in states}
    supported=set(states)-unknown
    residual=None
    sweeps=0
    if supported:
        for sweeps in range(1,10001):
            new={s:None for s in unknown}
            for s in supported:
                new[s]=sum(p*(r+(0 if n=="END" else values[n])) for n,p,r in adjacent[s])
            residual=max(abs(new[s]-values[s]) for s in supported)
            values=new
            if residual<=1e-6:
                break
    return values,sweeps,residual


def check_checkpoint(folder, game, threshold, visits, td, returns, triples, rewards, pairs, domain):
    expected,sweeps,residual=model_solution(triples,rewards,pairs,domain,threshold)
    info=read_json(folder/"model_convergence.json")
    assert info["sweeps"]==sweeps
    close(info["residual"],residual)
    assert info["converged"]==(residual is not None and residual<=1e-6 and all(v is not None for v in expected.values()))
    for row in read_csv(folder/"values.csv"):
        s=state_from(row)
        assert int(row["checkpoint"])==game
        close(row["source_visits"],visits[s])
        method=row["method"]
        if method=="model_based":
            value=expected.get(s)
            count=visits[s]
        elif method=="monte_carlo":
            value=statistics.mean(returns[s]) if returns[s] else None
            count=len(returns[s])
        else:
            value=td.get(s)
            count=visits[s]
        close(row["value"],value)
        close(row["visits"],count)
        if value is None:
            assert row["status"]!="observed"
        else:
            assert row["status"]=="observed"
    exported=read_csv(folder/"transition_model.csv")
    probability_sums=defaultdict(float)
    actual_keys=set()
    for row in exported:
        s,a=state_from(row),int(row["action"])
        close(row["pair_count"],pairs[s,a])
        if not pairs[s,a]:
            assert row["probability"]==row["mean_reward"]=="" and not flag(row["observed"])
            continue
        n="END" if row["next_state"]=="END" else tuple(json.loads(row["next_state"].replace("(","[").replace(")","]").replace("True","true").replace("False","false")))
        key=s,a,n
        actual_keys.add(key)
        close(row["count"],triples[key])
        close(row["probability"],triples[key]/pairs[s,a])
        close(row["mean_reward"],rewards[key]/triples[key])
        probability_sums[s,a]+=float(row["probability"])
    assert actual_keys==set(triples)
    for value in probability_sums.values():
        close(value,1)
    assert read_json(folder/"parameters.json")["checkpoint"]==game


def verify_run(path, kind, checkpoints):
    summary=read_json(path/"summary.json")
    c=summary["config"]
    rows=read_csv(path/"episodes.csv")
    assert len(rows)==c["games"]
    values,td={},{}
    counts,visits,triples,pairs=Counter(),Counter(),Counter(),Counter()
    rewards,returns=defaultdict(float),defaultdict(list)
    domain=set()
    decision_counts=Counter()
    if kind=="evaluation" and c["policy"].startswith("q_"):
        training=path.parents[2]/"q-learning"/c["policy"]/f"seed-{c['training_seed']}"
        for r in read_csv(training/"q_values.csv"):
            if int(r["visits"]):
                key=state_from(r),int(r["action"])
                values[key]=float(r["q_value"])
                counts[key]=int(r["visits"])
        fingerprint=hashlib.sha256(repr((sorted(values.items()),sorted(counts.items()))).encode()).hexdigest()
        assert summary["q_fingerprint_before"]==summary["q_fingerprint_after"]==fingerprint
    phase="training" if kind=="q-learning" else "evaluation"
    rng_seed=int.from_bytes(hashlib.sha256(f"{phase}|{c['policy']}|{c['seed']}".encode()).digest()[:8],"big")
    rng=random.Random(rng_seed)
    total_transitions=0
    for game,episode in enumerate(episodes(path/"transitions.jsonl.gz"),1):
        assert game<=len(rows)
        for step,r in enumerate(episode,1):
            assert r["game"]==game and r["step"]==step
            assert r["policy"]==c["policy"] and r["seed"]==c["seed"] and r["experiment"]==c["experiment"]
            assert len(episode)<=100
            s=tuple(r["observation"])
            n="END" if r["terminated"] else tuple(r["next_observation"])
            assert r["normalized_successor"]==("END" if n=="END" else list(n))
            assert all(isinstance(v,int) for v in s[:2]) and isinstance(s[2],bool)
            if step>1:
                prev=episode[step-2]
                assert prev["next_observation"]==r["observation"]
                assert not (prev["terminated"] or prev["truncated"] or prev["safety_cutoff"])
            assert not r["safety_cutoff"] or (step==100 and not r["terminated"] and not r["truncated"])
            natural=r["terminated"] and not r["truncated"] and not r["safety_cutoff"]
            reward=.5 if c["reward_scheme"]=="draw_bonus" and natural and r["raw_reward"]==0 else r["raw_reward"]
            close(r["learning_reward"],reward)
            assert r["raw_reward"] in (-1,0,1)
            if not r["terminated"]:
                close(r["raw_reward"],0)
            a=r["action"]
            assert a in (0,1)
            if c["policy"].startswith("hit_below"):
                threshold=int(c["policy"].rsplit("_",1)[1])
                assert a==int(s[0]<threshold)
            else:
                epsilon=c["epsilon"] if kind=="q-learning" else 0
                if epsilon and rng.random()<epsilon:
                    expected_action=rng.choice((0,1))
                else:
                    qs=[values.get((s,action),0) for action in (0,1)]
                    expected_action=rng.choice([action for action in (0,1) if qs[action]==max(qs)])
                assert a==expected_action
                if kind=="evaluation":
                    decision_counts["unvisited_state_decisions"]+=int(not any(counts.get((s,b),0) for b in (0,1)))
                    decision_counts["unvisited_action_decisions"]+=int(not counts.get((s,a),0))
            if kind=="q-learning":
                previous=values.get((s,a),0)
                successor=0 if r["terminated"] else max(values.get((n,b),0) for b in (0,1))
                values[s,a]=previous+.1*(reward+successor-previous)
                counts[s,a]+=1
            if kind=="fixed-policy":
                visits[s]+=1
                domain.add(s)
                if n!="END":
                    domain.add(n)
                triples[s,a,n]+=1
                pairs[s,a]+=1
                rewards[s,a,n]+=reward
                old=td.get(s,0)
                td[s]=old+.1*(reward+(0 if r["terminated"] else td.get(n,0))-old)
            total_transitions+=1
        last=episode[-1]
        assert last["terminated"] or last["truncated"] or last["safety_cutoff"]
        complete=last["terminated"] and not last["truncated"] and not last["safety_cutoff"]
        outcome=("win" if last["raw_reward"]>0 else "loss" if last["raw_reward"]<0 else "draw") if complete else "excluded"
        row=rows[game-1]
        assert (int(row["game"]),int(row["actions"]),row["outcome"])==(game,len(episode),outcome)
        for field in ("terminated","truncated","safety_cutoff"):
            assert flag(row[field])==last[field]
        assert flag(row["completed"])==complete
        close(row["raw_return"],sum(r["raw_reward"] for r in episode))
        close(row["learning_return"],sum(r["learning_reward"] for r in episode))
        if kind=="fixed-policy":
            if complete:
                # Independently sum each suffix, rather than call the MC learner.
                for i,r in enumerate(episode):
                    returns[tuple(r["observation"])].append(sum(v["learning_reward"] for v in episode[i:]))
            if game in checkpoints:
                check_checkpoint(path/f"checkpoint-{game}",game,threshold,visits,td,returns,triples,rewards,pairs,domain)
                assert read_json(path/f"checkpoint-{game}/parameters.json")["input_sha256"]==digest(path/"transitions.jsonl.gz")
    assert game==len(rows)
    expected_metrics=independent_metrics(rows)
    for metric,value in expected_metrics.items():
        close(summary["metrics"][metric],value)
    if kind=="evaluation":
        for metric in ("unvisited_state_decisions","unvisited_action_decisions"):
            close(summary["metrics"][metric],decision_counts[metric])
    if kind=="q-learning":
        exported=read_csv(path/"q_values.csv")
        for r in exported:
            s,a=state_from(r),int(r["action"])
            close(r["q_value"],values.get((s,a),0))
            close(r["visits"],counts[s,a])
            assert flag(r["observed"])==bool(counts[s,a])
            qs=[values.get((s,b),0) for b in (0,1)]
            greedy="|".join(str(b) for b in (0,1) if qs[b]==max(qs))
            assert r["greedy_actions"]==greedy
        assert sum(counts.values())==total_transitions
        for block in read_csv(path/"blocks.csv"):
            subset=rows[int(block["start_game"])-1:int(block["end_game"])]
            for field,value in independent_metrics(subset).items():
                close(block[field],value)
            complete=[r for r in subset if r["outcome"]!="excluded"]
            close(block["mean_learning_reward"],sum(float(r["learning_return"]) for r in complete)/len(complete) if complete else None)
    return dict(path=str(path),games=len(rows),transitions=total_transitions,
                checkpoints_checked=list(checkpoints) if kind=="fixed-policy" else [],
                **{k:expected_metrics[k] for k in ("truncated_games","safety_cutoffs","excluded_games")})


def verify(root):
    manifest=read_json(root/"manifest.json")
    settings=manifest["settings"]
    repository=__import__("pathlib").Path(__file__).resolve().parents[1]
    for name,sha256 in manifest.get("protected_files",{}).items():
        assert digest(repository/name)==sha256, f"Protected file changed: {name}"
    results=[]
    for kind,expected_runs,expected_games in [("fixed-policy",6,settings["fixed_games"]),
                                              ("q-learning",12,settings["training_games"]),
                                              ("evaluation",18,settings["evaluation_games"])]:
        runs=sorted((root/kind).glob("*/*/summary.json"))
        assert len(runs)==expected_runs
        for run in runs:
            assert read_json(run)["config"]["games"]==expected_games
            result=verify_run(run.parent,kind,settings["checkpoints"])
            result["path"]=str(run.parent.relative_to(root))
            results.append(result)
            print(f"Verified {result['path']}",flush=True)
    plot_index=read_json(root/"plots/index.json")
    for plot in plot_index:
        for source in plot["sources"]:
            assert digest(root/source["path"])==source["sha256"]
        assert (root/plot["png"]).is_file() and (root/plot["svg"]).is_file()
    # Derived aggregate metrics must match the saved per-seed evaluation rows.
    evaluation=read_csv(root/"tables/evaluation.csv")
    for row in evaluation:
        summary=read_json(root/"evaluation"/row["policy"]/f"seed-{row['evaluation_seed']}"/"summary.json")
        for field,value in summary["metrics"].items():
            close(row[field],value)
    for row in read_csv(root/"tables/evaluation_aggregate.csv"):
        values=[float(r[row["metric"]]) for r in evaluation if r["policy"]==row["policy"]]
        close(row["mean"],statistics.mean(values)); close(row["sample_std"],statistics.stdev(values))
        close(row["minimum"],min(values)); close(row["maximum"],max(values))
    wide_tables_checked=0
    for path in (root/"tables/fixed-policy").rglob("*.csv"):
        run=path.parents[1]
        relative=path.relative_to(root/"tables/fixed-policy")
        values=read_csv(root/"fixed-policy"/relative.parent/"values.csv")
        method,field,ace=path.stem.split("-")
        ace=bool(int(ace[-1]))
        expected={(state_from(r)[0],state_from(r)[1]):r[field] for r in values
                  if r["method"]==method and state_from(r)[2]==ace}
        for row in read_csv(path):
            for dealer in range(1,11):
                close(row[f"dealer_{dealer}"],expected[int(row["player_sum"]),dealer])
        wide_tables_checked+=1
    for path in (root/"tables/q-learning").rglob("*.csv"):
        relative=path.relative_to(root/"tables/q-learning")
        source=read_csv(root/"q-learning"/relative.parent/"q_values.csv")
        field,ace=path.stem.split("-")
        ace=bool(int(ace[-1]))
        action=1 if field.startswith("hit") or field=="q_hit" else 0
        lookup={(state_from(r)[0],state_from(r)[1]):r for r in source if int(r["action"])==action and state_from(r)[2]==ace}
        for row in read_csv(path):
            for dealer in range(1,11):
                reference=lookup[int(row["player_sum"]),dealer]
                if field=="policy":
                    expected=None if reference["state_observed"]=="False" else (2 if reference["greedy_actions"]=="0|1" else int(reference["greedy_actions"]))
                else:
                    expected=reference["visits"] if field.endswith("visits") else reference["q_value"]
                close(row[f"dealer_{dealer}"],expected)
        wide_tables_checked+=1
    result=dict(status="passed",independent_of_learning_classes=True,smoke=settings["smoke"],
                run_count=len(results),games=sum(r["games"] for r in results),
                transitions=sum(r["transitions"] for r in results),runs=results,
                plots_source_hashes_checked=len(plot_index),
                wide_tables_checked=wide_tables_checked,
                maximum_tolerance=1e-12,
                cutoff_investigation="No cutoffs" if not any(r["excluded_games"] for r in results) else "See run details; censored games excluded from outcome and MC metrics")
    write_json(root/"verification/audit.json",result)
    print(f"Audit passed: {len(results)} runs, {result['games']} games",flush=True)
    return result
