"""Tables and publication files built only from saved experiment results."""

import os
import statistics
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".venv" / "mpl-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm

from .experiment_io import read_csv, read_json, write_csv, write_json, state_from, digest

METHODS = ("model_based", "monte_carlo", "td")


def number(value):
    return float(value) if value not in (None, "") else None


def matrix(rows, field, ace, method=None, action=None, mask_unvisited=False):
    result = np.full((18, 10), np.nan)
    for row in rows:
        state = state_from(row)
        if state[2] != ace or (method and row.get("method") != method):
            continue
        if action is not None and int(row["action"]) != action:
            continue
        if mask_unvisited and row.get("state_observed") == "False":
            continue
        value = row.get(field)
        if field == "greedy_actions":
            value = 2 if value == "0|1" else int(value)
        value = number(value)
        if value is not None:
            result[state[0] - 4, state[1] - 1] = value
    return result


def wide(path, array):
    write_csv(path, [dict(player_sum=player, **{f"dealer_{dealer}": None if np.isnan(array[player-4,dealer-1])
               else float(array[player-4,dealer-1]) for dealer in range(1,11)}) for player in range(4,22)])


def heat(ax, data, title, vmin=None, vmax=None, policy=False):
    cmap = ListedColormap(["#3c78b5", "#eaa33d", "#a775c3"]) if policy else plt.get_cmap("viridis").copy()
    cmap.set_bad("#dddddd")
    kwargs = dict(cmap=cmap, origin="lower", aspect="auto", extent=(.5,10.5,3.5,21.5))
    if policy:
        kwargs["norm"] = BoundaryNorm([-.5,.5,1.5,2.5], 3)
    else:
        kwargs.update(vmin=vmin, vmax=vmax)
    im = ax.imshow(np.ma.masked_invalid(data), **kwargs)
    ax.set(title=title, xlabel="Dealer showing card", ylabel="Player sum",
           xticks=range(1,11), yticks=range(4,22,2))
    bar = ax.figure.colorbar(im, ax=ax, shrink=.8)
    if policy:
        bar.set_ticks([0,1,2], labels=["Stick", "Hit", "Tie"])


def report(root):
    plots = root / "plots"
    plots.mkdir(exist_ok=True)
    index = []

    def save(fig, name, sources):
        fig.savefig(plots / f"{name}.png", dpi=125)
        fig.savefig(plots / f"{name}.svg")
        plt.close(fig)
        index.append(dict(name=name, png=f"plots/{name}.png", svg=f"plots/{name}.svg",
                          sources=[dict(path=str(p.relative_to(root)), sha256=digest(p)) for p in sources]))

    checkpoint_summary, selected_rows, method_diffs, fixed_summary = [], [], [], []
    for run in sorted((root / "fixed-policy").glob("*/*")):
        summary = read_json(run / "summary.json")
        config = summary["config"]
        fixed_summary.append(dict(policy=config["policy"], seed=config["seed"], experiment=config["experiment"], **summary["metrics"]))
        folders = sorted(run.glob("checkpoint-*"), key=lambda p:int(p.name.split("-")[-1]))
        checkpoints = [int(p.name.split("-")[-1]) for p in folders]
        value_sets = [read_csv(p / "values.csv") for p in folders]
        last_td = [r for r in value_sets[-1] if r["method"] == "td" and int(r["visits"]) > 0]
        rare = sorted(last_td, key=lambda r:(int(r["visits"]),state_from(r)))[:3]
        frequent = sorted(last_td, key=lambda r:(-int(r["visits"]),state_from(r)))[:3]
        for cp, folder, values in zip(checkpoints, folders, value_sets):
            info = read_json(folder / "model_convergence.json")
            base = dict(policy=config["policy"], seed=config["seed"], checkpoint=cp)
            checkpoint_summary.append(dict(**base, domain_size=info["domain_size"],
                sweeps=info["sweeps"], residual=info["residual"], converged=info["converged"],
                supported_converged=info["supported_converged"],
                unsupported_policy_pairs=info["unsupported_policy_pairs"], successor_affected=info["successor_affected"],
                missing_grid_states=sum(r["value"]=="" for r in values if r["method"]=="model_based")))
            look = {(state_from(r),r["method"]):r for r in values}
            for category, chosen in [("rare",rare),("frequent",frequent)]:
                for item in chosen:
                    state = state_from(item)
                    for method in METHODS:
                        row = look[state,method]
                        selected_rows.append(dict(**base, category=category,
                            player_sum=state[0], dealer_showing=state[1], usable_ace=state[2],
                            final_visits=int(item["visits"]), method=method,
                            visits=int(row["visits"]), value=number(row["value"]),status=row["status"]))
            for a,b in [("model_based","monte_carlo"),("model_based","td"),("monte_carlo","td")]:
                pairs=[(number(look[s,a]["value"]),number(look[s,b]["value"])) for s,_ in look if _==a]
                diffs=[abs(x-y) for x,y in pairs if x is not None and y is not None]
                method_diffs.append(dict(**base, comparison=f"{a}_vs_{b}", comparable_states=len(diffs),
                                        mean_absolute_difference=statistics.mean(diffs) if diffs else None,
                                        max_absolute_difference=max(diffs) if diffs else None))
            for ace in (False,True):
                table_dir=root/"tables"/"fixed-policy"/config["policy"]/f"seed-{config['seed']}"/f"checkpoint-{cp}"
                for method in METHODS:
                    for field in ("value","visits"):
                        wide(table_dir/f"{method}-{field}-ace{int(ace)}.csv",matrix(values,field,ace,method))
        for ace in (False,True):
            fig, axes=plt.subplots(3,3,figsize=(13,12),layout="constrained",squeeze=False)
            for i,(cp,values) in enumerate(zip(checkpoints,value_sets)):
                for j,method in enumerate(METHODS):
                    heat(axes[i,j],matrix(values,"value",ace,method),f"{method}, {cp} games",-1,1)
            fig.suptitle(f"Fixed {config['policy']}, seed {config['seed']}, usable ace={ace}\nV estimates; gray = missing/unsupported")
            sources=[p/"values.csv" for p in folders]
            save(fig,f"fixed-values-{config['policy']}-seed{config['seed']}-ace{int(ace)}",sources)
            fig, axes=plt.subplots(1,3,figsize=(13,5),layout="constrained",squeeze=False)
            maximum=max(int(r["visits"]) for r in value_sets[-1] if r["method"]=="td")
            for i,(cp,values) in enumerate(zip(checkpoints,value_sets)):
                heat(axes[0,i],matrix(values,"visits",ace,"td"),f"{cp} games",0,maximum)
            fig.suptitle(f"State visits: {config['policy']}, seed {config['seed']}, usable ace={ace}\nDisplay grid includes unvisited cells")
            save(fig,f"fixed-visits-{config['policy']}-seed{config['seed']}-ace{int(ace)}",sources)
    write_csv(root/"tables/fixed_summary.csv",fixed_summary)
    write_csv(root/"tables/checkpoint_summary.csv",checkpoint_summary)
    write_csv(root/"tables/selected_states.csv",selected_rows)
    write_csv(root/"tables/method_differences.csv",method_diffs)

    training_summaries=[]
    for group in sorted((root/"q-learning").iterdir()):
        runs=sorted(group.glob("seed-*"))
        fig,axes=plt.subplots(3,3,figsize=(14,10),layout="constrained",squeeze=False)
        for column,run in enumerate(runs):
            summary=read_json(run/"summary.json")
            config=summary["config"]
            training_summaries.append(dict(policy=config["policy"], seed=config["seed"], **summary["metrics"]))
            blocks=read_csv(run/"blocks.csv")
            x=[int(r["end_game"]) for r in blocks]
            for i,field in enumerate(("mean_raw_reward","mean_learning_reward")):
                axes[i,column].plot(x,[float(r[field]) for r in blocks],linewidth=1)
                axes[i,column].set(title=f"Seed {config['seed']}: {field}",xlabel="Training games",ylabel="Mean per block",ylim=(-1,1))
                axes[i,column].axhline(0,color="gray",lw=.5)
            for field in ("win_rate","loss_rate","draw_rate"):
                axes[2,column].plot(x,[float(r[field]) for r in blocks],label=field)
            axes[2,column].set(xlabel="Training games",ylabel="Outcome rate",ylim=(0,1))
            axes[2,column].legend(fontsize=8)
            qrows=read_csv(run/"q_values.csv")
            state_visits={}
            for row in qrows:
                state=state_from(row)
                state_visits[state]=state_visits.get(state,0)+int(row["visits"])
            visit_max=max(state_visits.values(),default=1)
            policyfig,pa=plt.subplots(2,3,figsize=(13,9),layout="constrained",squeeze=False)
            for i,ace in enumerate((False,True)):
                p=matrix(qrows,"greedy_actions",ace,action=0,mask_unvisited=True)
                hit=matrix(qrows,"q_value",ace,action=1)
                stick=matrix(qrows,"q_value",ace,action=0)
                visits=matrix(qrows,"visits",ace,action=1)+matrix(qrows,"visits",ace,action=0)
                margin=np.where(visits>0,hit-stick,np.nan)
                heat(pa[i,0],p,f"Greedy actions, usable ace={ace}",policy=True)
                heat(pa[i,1],margin,"Q(Hit) - Q(Stick)",-2,2)
                heat(pa[i,2],visits,"State-action visits (sum)",0,max(1,visit_max))
                for field,arr in [("policy",p),("q_hit",hit),("q_stick",stick),("hit_visits",matrix(qrows,"visits",ace,action=1)),
                                  ("stick_visits",matrix(qrows,"visits",ace,action=0))]:
                    wide(root/"tables/q-learning"/config["policy"]/f"seed-{config['seed']}"/f"{field}-ace{int(ace)}.csv",arr)
            policyfig.suptitle(f"Training final: {config['policy']}, seed {config['seed']}\nGray policy cells = unvisited state; untried actions are initialized zero")
            save(policyfig,f"q-policy-{config['policy']}-seed{config['seed']}",[run/"q_values.csv"])
        fig.suptitle(f"Training only: {group.name}; nonoverlapping 1,000-game blocks\nRaw and learning reward have distinct meanings")
        save(fig,f"training-{group.name}",[r/"blocks.csv" for r in runs])
    write_csv(root/"tables/training_summary.csv",training_summaries)

    evaluation=[]
    for path in sorted((root/"evaluation").glob("*/*/summary.json")):
        summary=read_json(path)
        c=summary["config"]
        evaluation.append(dict(policy=c["policy"],experiment=c["experiment"],training_seed=c["training_seed"],
                               evaluation_seed=c["seed"],**summary["metrics"]))
    write_csv(root/"tables/evaluation.csv",evaluation)
    policies=["hit_below_20","hit_below_17","q_standard_eps0.2","q_standard_eps0","q_draw_bonus_eps0.2","q_draw_bonus_eps0"]
    aggregate=[]
    for policy in policies:
        rows=[r for r in evaluation if r["policy"]==policy]
        for metric in ("mean_raw_reward","mean_draw_bonus_utility","win_rate","loss_rate","draw_rate"):
            values=[r[metric] for r in rows]
            aggregate.append(dict(policy=policy,metric=metric,mean=statistics.mean(values),
                                  sample_std=statistics.stdev(values),minimum=min(values),maximum=max(values),seeds=len(values)))
    write_csv(root/"tables/evaluation_aggregate.csv",aggregate)
    changes=[]
    for epsilon in ("0.2","0"):
        for seed in (11,22,33):
            standard=read_csv(root/f"q-learning/q_standard_eps{epsilon}/seed-{seed}/q_values.csv")
            bonus=read_csv(root/f"q-learning/q_draw_bonus_eps{epsilon}/seed-{seed}/q_values.csv")
            pairs=[(a,b) for a,b in zip(standard,bonus) if a["action"]=="0" and a["state_observed"]==b["state_observed"]=="True"]
            changes.append(dict(epsilon=epsilon,seed=seed,both_visited_states=len(pairs),
                                changed_greedy_action_sets=sum(a["greedy_actions"]!=b["greedy_actions"] for a,b in pairs)))
    write_csv(root/"tables/policy_changes.csv",changes)
    labels=["Fixed 20","Fixed 17","Q std .2","Q std 0","Q bonus .2","Q bonus 0"]
    for name,fields in [("evaluation-rewards",("mean_raw_reward","mean_draw_bonus_utility")),
                        ("evaluation-outcomes",("win_rate","loss_rate","draw_rate"))]:
        fig,axes=plt.subplots(1,len(fields),figsize=(7*len(fields),5),layout="constrained",squeeze=False)
        for i,field in enumerate(fields):
            ax=axes[0,i]
            for j,seed in enumerate((11,22,33)):
                ys=[next(r[field] for r in evaluation if r["policy"]==p and r["training_seed"]==seed) for p in policies]
                ax.scatter(np.arange(6)+(j-1)*.12,ys,label=f"Training seed {seed}",s=35)
            means=[next(r["mean"] for r in aggregate if r["policy"]==p and r["metric"]==field) for p in policies]
            ax.plot(range(6),means,"k_",markersize=15,label="Three-seed mean")
            ax.set(title=field,xticks=range(6),xticklabels=labels,ylabel="Evaluation metric")
            ax.tick_params(axis="x",rotation=35)
            if "rate" in field:
                ax.set_ylim(0,1)
            else:
                ax.set_ylim(-.5,.25)
            ax.legend(fontsize=8)
        fig.suptitle("Frozen evaluation only: 10,000 new games per policy and seed (full mode)")
        save(fig,name,[root/"tables/evaluation.csv",root/"tables/evaluation_aggregate.csv"])
    write_json(plots/"index.json",index)
    print(f"Reports: {len(index)} figures, PNG and SVG; all tables read from saved runs",flush=True)
