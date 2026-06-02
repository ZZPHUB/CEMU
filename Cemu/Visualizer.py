# ============================================================
# CEMU Visualizer Module — Interactive Memory View
# CEMU 可视化模块 — 交互式内存视图
# ============================================================
# 支持单时刻和多时刻可视化。多时刻时每个 Step 独立表格并排显示。
# 点击列头可动态切换 ColorMap，无需重新运行 Python。
#
# Supports single-step and multi-step visualization.
# Click any column header to dynamically switch the ColorMap.

import os
import json


class MemoryViz:
    """
    Memory visualization utilities.
    内存可视化工具。
    """

    @staticmethod
    def View(Steps, ColorMap=None, OutputPath="memory_viz.html"):
        """
        单时刻或多时刻数组可视化。
        Visualize arrays at one or multiple time steps.

        :param Steps:
           单时刻（向后兼容）| Single step (backward compat):
             dict {label: list}
           多时刻 | Multi step:
             list of dict:
               {"label": "Step0", "arrays": {...}}
        :param ColorMap:
           单时刻时初始值 | Initial ColorMap for single step
        :param OutputPath: str — 输出 HTML 文件路径
        """

        # ---------- 解析输入 ----------
        if isinstance(Steps, dict):
            if not Steps:
                raise ValueError("Steps dict must not be empty")
            StepList = [{"label": "", "arrays": Steps, "color_map": ColorMap}]
        elif isinstance(Steps, list):
            if not Steps:
                raise ValueError("Steps list must not be empty")
            StepList = []
            for item in Steps:
                if not isinstance(item, dict):
                    raise TypeError(f"Each step must be a dict, got: {item}")
                label = item.get("label", "")
                arrays = item.get("arrays", {})
                if not isinstance(arrays, dict) or not arrays:
                    raise ValueError(f"Each step's 'arrays' must be a non-empty dict")
                StepList.append({"label": label, "arrays": arrays})
        else:
            raise TypeError(f"Steps must be dict or list, got {type(Steps)}")

        # ---------- 校验长度 ----------
        for si, step in enumerate(StepList):
            arrays = step["arrays"]
            lbls = list(arrays.keys())
            n = len(arrays[lbls[0]])
            for k in lbls:
                if len(arrays[k]) != n:
                    raise ValueError(
                        f"Step '{step['label'] or si}' array '{k}' length mismatch"
                    )

        # ---------- 构建 HTML ----------
        TableHtmls = []
        TableScripts = []

        for si, step in enumerate(StepList):
            label = step["label"]
            arrays = step["arrays"]
            ArrayLabels = list(arrays.keys())
            ArrayLen = len(arrays[ArrayLabels[0]])
            TableId = f"t{si}"

            # 将数据转为 JSON 嵌入 | Serialize data to JSON for embedding
            # 按行组织: [{"id": 0, "A": 1.0, "B": 2.0}, ...]
            rows_data = []
            for i in range(ArrayLen):
                row = {"_i": i}
                for lbl in ArrayLabels:
                    row[lbl] = arrays[lbl][i]
                rows_data.append(row)
            data_json = json.dumps(rows_data)

            # 表头（列头可点击）| Clickable column headers
            HeaderCells = '<th class="idx-hdr" onclick="clearCm(\'' + TableId + '\')">Idx</th>'
            for lbl in ArrayLabels:
                HeaderCells += (
                    f'<th class="cm-hdr" onclick="setCm(\'{TableId}\',\'{lbl}\')"'
                    f' data-col="{lbl}" data-table="{TableId}">{lbl}</th>'
                )

            # 表体（初始无背景色）| Body rows (initially no background)
            Rows = []
            for i in range(ArrayLen):
                Cells = f'<td class="idx">{i}</td>'
                for lbl in ArrayLabels:
                    Cells += f"<td>{arrays[lbl][i]}</td>"
                Rows.append(f'<tr id="{TableId}_r{i}">{Cells}</tr>')
            RowsHtml = "\n".join(Rows)

            disp = label if label else f"Step {si}"

            TableHtmls.append(f"""<div class="step-table">
<h2>{disp}</h2>
<div class="cm-indicator" id="{TableId}_ind"></div>
<table id="{TableId}">
<thead><tr>{HeaderCells}</tr></thead>
<tbody>{RowsHtml}</tbody>
</table>
</div>""")

            TableScripts.append(
                f'var {TableId}_data = {data_json};'
            )

        TablesHtml = "\n".join(TableHtmls)
        ScriptsHtml = "\n".join(TableScripts)
        nSteps = len(StepList)

        Html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CEMU Memory View</title>
<style>
  body {{ font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace;
          background: #1a1a2e; color: #e0e0e0; padding: 24px; }}
  h1 {{ font-size: 18px; font-weight: normal; color: #888; margin: 0 0 16px 0; }}
  .container {{ display: flex; flex-wrap: wrap; gap: 24px; align-items: flex-start; }}
  .step-table {{ flex: 0 0 auto; }}
  .step-table h2 {{ font-size: 14px; font-weight: normal; color: #4fc3f7;
                    margin: 0 0 4px 0; }}
  .cm-indicator {{ font-size: 11px; color: #ff9800; margin-bottom: 4px; min-height: 16px; }}
  table {{ border-collapse: collapse; }}
  th, td {{ padding: 4px 16px 4px 8px; text-align: right;
            border-bottom: 1px solid #333; }}
  th {{ color: #888; font-weight: normal; font-size: 13px; cursor: pointer; }}
  th:hover {{ color: #fff; background: #333; }}
  th.active {{ color: #ff9800; text-decoration: underline; }}
  td {{ font-size: 14px; }}
  td.idx, th.idx-hdr {{ color: #666; font-size: 12px; cursor: pointer; }}
</style>
</head>
<body>
<h1>CEMU Memory View — {nSteps} step{'s' if nSteps>1 else ''}</h1>
<p style="color:#666;font-size:12px;margin:0 0 16px 0;">
  Click any column header to set as ColorMap for that table.
  Click Idx to clear.
</p>
<div class="container">
{TablesHtml}
</div>
<script>
{ScriptsHtml}

function setCm(tid, col) {{
  var data = window[tid + '_data'];
  if (!data || data.length === 0) return;

  // 提取该列的值 | Extract column values
  var vals = data.map(function(r) {{ return r[col]; }});
  var mn = Math.min.apply(null, vals);
  var mx = Math.max.apply(null, vals);
  var rng = mx - mn;

  // 更新该表格所有行的背景色 | Update row backgrounds
  for (var i = 0; i < data.length; i++) {{
    var row = document.getElementById(tid + '_r' + i);
    if (!row) continue;
    if (rng === 0) {{
      row.style.background = '';
      continue;
    }}
    var norm = (vals[i] - mn) / rng;
    var hue = 240 * (1 - norm);
    row.style.background = 'hsl(' + hue.toFixed(0) + ', 70%, 85%)';
  }}

  // 更新表头高亮 | Update header highlight
  var headers = document.querySelectorAll('#' + tid + ' th.cm-hdr');
  for (var j = 0; j < headers.length; j++) {{
    headers[j].classList.remove('active');
    if (headers[j].getAttribute('data-col') === col) {{
      headers[j].classList.add('active');
    }}
  }}

  // 更新指示器 | Update indicator
  var ind = document.getElementById(tid + '_ind');
  if (ind) ind.textContent = 'Colormap: ' + col;
}}

function clearCm(tid) {{
  var data = window[tid + '_data'];
  if (!data) return;

  for (var i = 0; i < data.length; i++) {{
    var row = document.getElementById(tid + '_r' + i);
    if (row) row.style.background = '';
  }}

  var headers = document.querySelectorAll('#' + tid + ' th.cm-hdr');
  for (var j = 0; j < headers.length; j++) {{
    headers[j].classList.remove('active');
  }}

  var ind = document.getElementById(tid + '_ind');
  if (ind) ind.textContent = '';
}}
</script>
</body>
</html>"""

        with open(OutputPath, 'w', encoding='utf-8') as f:
            f.write(Html)

        print(f"[MemoryViz] Report saved to: {os.path.abspath(OutputPath)}")
