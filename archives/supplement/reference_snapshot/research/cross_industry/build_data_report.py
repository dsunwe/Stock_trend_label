"""Build the human-readable data-stage report and private snapshot archive."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    sample = read('sample_manifest.json')
    independent = read('newaudit/independent_validation.json')
    design = read('newaudit/design_validation.json')
    readiness = read('data_readiness.json')
    splits = read('corporate_action_sources.json')
    assert independent['passed'] and design['passed'] and readiness['data_accepted']
    sectors = dict(zip(sample['sectors'], ['信息技术','通信服务','非必需消费','必需消费','医疗保健','金融','工业','能源','原材料','公用事业','房地产']))
    asset_sector = {a: sectors[s] for s, assets in sample['sectors'].items() for a in assets}
    rows = []
    for symbol in sample['all_assets']:
        a = read(f'newaudit/{symbol}.audit.json')
        role = '原项目' if symbol in sample['original_assets'] else '新增'
        rows.append(f'<tr><td><b>{symbol}</b></td><td>{asset_sector[symbol]}</td><td>{role}</td><td>{a["rows"]:,}</td><td>{a["dividend_dates"]}</td><td>{len(a["split_events"])}</td><td>通过</td></tr>')
    source_rows = ''.join(f'<li>{r["symbol"]} · {r["date"]} · {r["ratio"]}:1 — <a href="{html.escape(r["source"],quote=True)}">发行人公告／SEC文件</a></li>' for r in splits['split_events'])
    max_error = max(a['dividend_factor_max_relative_step_error'] for a in independent['assets'])
    report = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>25只股票：数据与实验准备核对</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f4f6f9;color:#172a40;font:16px/1.75 system-ui,-apple-system,"Microsoft YaHei",sans-serif}}main{{max-width:1000px;margin:32px auto;padding:34px;background:white;border-radius:14px}}h1{{font-size:29px;line-height:1.35;margin:8px 0 20px}}h2{{font-size:20px;margin:30px 0 10px}}p{{margin:10px 0}}.tag{{color:#1b6b52;font-weight:700}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}}.card{{padding:15px;background:#eef5f8;border-radius:9px}}.card strong{{display:block;font-size:26px}}.note{{background:#fff7e7;border-left:4px solid #cb983d;padding:14px 18px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:8px 10px;text-align:left;border-bottom:1px solid #dce5ed}}th{{background:#eaf0f7}}.scroll{{overflow:auto}}small,footer{{color:#566a80}}a{{color:#176ac1}}details{{margin-top:20px}}summary{{cursor:pointer;font-weight:650}}@media(max-width:650px){{main{{margin:0;padding:20px;border-radius:0}}.cards{{grid-template-columns:1fr}}h1{{font-size:25px}}}}@media print{{body{{background:white}}main{{margin:0;padding:0}}tr{{break-inside:avoid}}}}
    </style></head><body><main><div class="tag">2026-10-21 · 数据准备完成 · 模型训练尚未开始</div><h1>25只股票：数据与实验准备核对</h1>
    <p>原来的 <b>AAPL、NVDA、TSLA</b> 和新增22只全部保留，覆盖11个行业。这个版本固定共同数据与比较规则，尚未产生任何新的模型准确率。</p>
    <div class="cards"><div class="card"><strong>25 / 25</strong>股票通过数据检查</div><div class="card"><strong>2,513</strong>每只相同交易日数</div><div class="card"><strong>62,825</strong>原始日频记录总数</div></div>
    <h2>已完成的工作</h2><ul><li>统一下载2016-07-22至2026-07-22的Yahoo行情，保留原始响应、时间、网址和哈希。</li><li>独立交易日历核对及字段、事件、哈希等<b>{independent['checks']}项检查通过，0项失败</b>。没有缺失、重复、非正价格、负成交量或OHLC顺序问题；未插值、删异常值或换股票。</li><li>9次已记录拆股的比例和首个调整交易日与发行人／SEC记录一致。878个分红日的调整因子内部一致性通过，最大相对差异{max_error:.2e}。</li><li>六项技术指标和已知历史价差已为全部25只重建。独立重算<b>{design['independent_label_comparisons']:,}个标签，0处不一致</b>；{design['asset_label_split_checks']:,}项切分检查无标签端点越界。</li></ul>
    <h2>这轮的统一口径</h2><p>主价格使用Yahoo的<b>拆股调整Close</b>，不含分红总回报调整；成交量使用同一来源的原始返回序列，不再重复复权。AdjClose、分红与拆股记录保留用于审核。分红因子检查使用的是同一供应商字段，不能当成每笔分红都经过独立公告验证。</p>
    <div class="note"><b>新旧来源存在成交量差异。</b>例如TSLA在2019-10-23，Yahoo为78,916,500，旧Nasdaq文件为168,242,616。仅凭差异不能判断哪一个正确。这轮已从统一新数据重建全部特征，原来的文件和实验结果保持原样。拆股前后成交量诊断也不能独立证明每一个历史股数完全正确。</div>
    <h2>固定的实验安排</h2><div class="scroll"><table><thead><tr><th>项目</th><th>安排</th></tr></thead><tbody><tr><td>模型</td><td>LR、XGBoost；双方输入各用同样的4个参数候选，在训练内向前验证</td></tr><tr><td>两种标签</td><td>L1：未来5日均价 vs 过去5日均价；L2：未来5日均价 vs 当前收盘价</td></tr><tr><td>主要比较</td><td>M0：仅标签的已知历史成分；M1：相同成分加六项技术指标。L2的M0为固定常量比较器。</td></tr><tr><td>补充比较</td><td>仅L1：加入波动率控制，检查其余五个指标的增量；不额外扩展模型家族</td></tr><tr><td>开发期评估</td><td>5个连续测试折，共1250个预测日期；每折重新在训练数据内选参</td></tr><tr><td>后期检验</td><td>2024-11-26至2026-07-14，共406个日期；不使用后期成绩调参</td></tr><tr><td>结果汇总</td><td>全部25只、原3只、新增22只固定同时展示；统计保持股票之间的日期相关性</td></tr></tbody></table></div>
    <p>每只准备2457个预测起点：2045个开发日期、6个边界隔离日期、406个后期日期。6个隔离日期保留在文件中并明确标记，不进入这两段评估。</p>
    <h2>最终样本与检查结果</h2><div class="scroll"><table><thead><tr><th>代码</th><th>行业</th><th>角色</th><th>日数</th><th>分红日数</th><th>拆股次数</th><th>结构检查</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    <h2>下一阶段</h2><p>实现并验证训练和统计程序，然后按固定方案运行全部25只股票。现阶段只能确认数据和实验输入已准备好，不能据此判断最终预测效果或论文接收机会。</p><p>这是按行业覆盖选择的存续股票样本，仍有选择与幸存者偏差。原3只的历史区间已经分析过，不能称为全新的前瞻测试。全部25只股票等权汇总也不等于行业等权。</p>
    <details><summary>拆股核对来源与复权说明</summary><ol>{source_rows}</ol><p><a href="https://ca.finance.yahoo.com/quote/AAPL/history/">Yahoo历史价格字段说明</a> · <a href="https://in.help.yahoo.com/kb/adjusted-close-sln28256.html">Yahoo调整收盘价说明</a> · <a href="https://github.com/gerrymanoim/exchange_calendars">独立交易日历工具</a></p></details><footer><p>数据准备报告；不包含新模型成绩。数据快照包保留输入与审计记录，代码及固定设计位于项目research/cross_industry目录。</p></footer></main></body></html>'''
    report_path = out / 'Cross_Industry_25_Data_Readiness.html'
    report_path.write_text(report)
    archive_path = out / 'Cross_Industry_25_Data_Snapshot.zip'
    # Archive only private input/cache/audit artifacts, not the Git-backed source tree.
    files = sorted(p for folder in ('newdata','newaudit') for p in (HERE/folder).rglob('*') if p.is_file() and p.suffix != '.tmp')
    manifest = {str(p.relative_to(HERE)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}
    metadata = {'created_utc':datetime.now(timezone.utc).isoformat(),'files':manifest,'source_code_location':'Project repository research/cross_industry; source not duplicated in this private data archive.','protocol_sha256':hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),'sample_sha256':hashlib.sha256((HERE/'sample_manifest.json').read_bytes()).hexdigest(),'use':'Private academic snapshot. API access does not establish public redistribution rights. No model fitting has been performed.'}
    with zipfile.ZipFile(archive_path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files: z.write(p,str(p.relative_to(HERE)))
        z.writestr('archive_manifest.json',json.dumps(metadata,indent=2)+'\n')
        z.write(report_path,report_path.name)
    with zipfile.ZipFile(archive_path) as z:
        assert z.testzip() is None
        for name, item in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == item['sha256']
    print(json.dumps({'report':str(report_path),'archive':str(archive_path),'archived_files':len(files),'archive_bytes':archive_path.stat().st_size}))


if __name__ == '__main__':
    main()
