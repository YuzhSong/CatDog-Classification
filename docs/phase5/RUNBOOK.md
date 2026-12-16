# 冻结及正式验收

以第五阶段分支的完整仓库为工作目录，使用现有服务器的项目环境。ORIGINAL 和 PHASE4 分别指向原项目和第四阶段的根目录。先核验清单，再按已经冻结的范围执行，不能重命名旧权重的阶段。检查点仅从清单指定的可信位置读取。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
python scripts/phase5_freeze.py
python -u scripts/phase5_test.py --original "$ORIGINAL" --phase4 "$PHASE4" --final-test 2>&1 | tee -a docs/phase5/run.log
python scripts/phase5_report.py
tar -C outputs/phase5 -czf outputs/phase5/catdog-demo.tar.gz demo
sha256sum outputs/phase5/catdog-demo.tar.gz
```

省略 --final-test 仅进行权重和 Demo 检查。独立测试入口在全部 21 份哈希、配置、轮次和四份 Demo 检查成功后才开始模型评估。中断后从原目录恢复，保留已完成记录。报告脚本仅读取归档，无需模型和图像。校验通过后交接包，禁止将包或权重提交 Git。未授权发布 Release。
