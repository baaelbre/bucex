"""Run one stage or the complete Uccle study. Use --profile paper for inference."""
import argparse
from pathlib import Path
from .trends.plan import settings, jobs, llt_jobs, ROOT, GROUPS
from .trends.storage import complete, signature


def run(stage=None, argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    if stage is None:
        cli.add_argument('stage', choices=['plan','status','check',*GROUPS,'fit','report','all'])
    cli.add_argument('--profile', choices=['smoke','pilot','screen','paper','final'], default='smoke')
    cli.add_argument('--out', type=Path, help='Base output directory. Profile is appended.')
    cli.add_argument('--workers', type=int)
    cli.add_argument('--task', type=int, help='One-based task number from plan.')
    args=cli.parse_args(argv)
    spec, base = settings()
    stage = stage or args.stage
    plan = llt_jobs(base) if stage=='llt' else jobs(spec,base)
    dest = (args.out or ROOT/'results_110').resolve()
    root = dest/args.profile
    if args.task is not None and (stage!='fit' or not 1<=args.task<=len(plan)):
        cli.error('Use fit --task N with an index from plan.')
    if stage in ('plan','status'):
        for i,j in enumerate(plan,1):
            status=''
            if stage == 'status':
                ok=complete(root/j.path,j,signature(j,base,spec,args.profile),verify=True)
                status='done' if ok else 'pending'
            print(f'{i:2}  {j.group:12}  {j.path:52} {status}')
        return
    from .trends.runner import fit_one, preflight
    if stage=='check':
        preflight(dest/'preflight',spec,base,plan)
        return
    if stage!='report':
        targets=[j for j in plan if stage in (j.group,'all','fit') or (stage=='sensitivity' and j.group=='main')]
        if args.task:
            targets=[plan[args.task-1]]
        for j in targets:
            fit_one(root,j,base,spec,args.profile,workers=args.workers)
    if stage=='sensitivity':
        from .sensitivity import summarize
        summarize(root,args.profile)
    if stage=='llt':
        from .llt import summarize
        summarize(root,args.profile)
    if stage in ('all','report'):
        from .trends.report import build
        build(root,plan,spec,base,args.profile)
        if args.profile in ('paper', 'smoke'):
            from .figures import build as render, arguments
            render(arguments(['--input',str(root),'--out',str(root/'plots')]
                   + (['--smoke','--dpi','100'] if args.profile=='smoke' else [])))


if __name__ == '__main__':
    run()

