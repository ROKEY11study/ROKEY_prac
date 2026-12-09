"""Export searchable 198-category tables, confusion pairs and a portable CSV bundle."""
import argparse
import html
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd


HTML = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Hub 71713 상품 검출 평가</title>
<style>
body { background: #f3f5f8; color:#15213a; font: 15px/1.55 system-ui,sans-serif; max-width:1250px; margin:auto; padding:32px 18px; }
h1,h2 { line-height:1.25; } h1 { margin:0; } h2 { margin-top:0; }
main { display:grid; gap:20px; } article { background:white; padding:clamp(12px, 2vw, 26px); border:1px solid #d7e0e9; border-radius:10px; }
p { max-width:80ch; } a { color:#125595; } .table-scroll { overflow:auto; max-height:620px; }
table { width:100%; border-collapse:collapse; text-align:right; white-space:nowrap; font-variant-numeric:tabular-nums; }
th,td { border-bottom:1px solid #dfe5ec; padding:8px 12px; }
th { position:sticky; top:0; background:#e8eef7; cursor:pointer; color:#153661; }
td:first-child,th:first-child { text-align:left; } tr:nth-child(even) td { background:#f8fafd; }
input,select { color:inherit; font:inherit; margin:0 0 14px 6px; padding:5px; }
@media (max-width:600px) { body { padding:14px 8px; } }
</style></head><body><main>
<header><h1>상품 198종 객체 검출 평가</h1><p>고정 Holdout 9,778개 작업 그룹. F1은 confidence 0.25와 IoU 0.50, AP는 confidence 0.001부터 계산했습니다.</p></header>
{content}
</main><script>
document.querySelectorAll('article').forEach(section => {{
  const search = section.querySelector('input');
  const table = section.querySelector('table');
  if (!table) return;
  const tbody = table.tBodies[0];
  if (search) search.addEventListener('input', () => {{
    const q = search.value.trim().toLocaleLowerCase('ko');
    Array.from(tbody.rows).forEach(row => {{ row.hidden = !row.cells[0].textContent.toLocaleLowerCase('ko').includes(q); }});
  }});
  Array.from(table.tHead.rows[0].cells).forEach((th, i) => {{
    th.tabIndex = 0;
    function sort() {{
      const dir = th.getAttribute('aria-sort') === 'ascending' ? -1 : 1;
      Array.from(table.tHead.rows[0].cells).forEach(cell => cell.removeAttribute('aria-sort'));
      th.setAttribute('aria-sort',dir === 1 ? 'ascending' : 'descending');
      const rows = Array.from(tbody.rows);
      rows.sort((a,b) => {{
        const x=a.cells[i].textContent.trim(), y=b.cells[i].textContent.trim();
        const ax=Number(x.replace(/[% ,]/g,'')), by=Number(y.replace(/[% ,]/g,''));
        return dir * (x && y && Number.isFinite(ax) && Number.isFinite(by) ? ax - by : x.localeCompare(y,'ko'));
      }});
      tbody.append(...rows);
    }}
    th.addEventListener('click',sort);
    th.addEventListener('keydown',e => {{if(e.key === 'Enter' || e.key === ' ') {{e.preventDefault();sort();}}}});
  }});
}});
</script></body></html>"""


def rows_as_table(frame, percentage):
    formatted = frame.copy()
    for column in percentage:
        if column in formatted:
            formatted[column] = formatted[column].map(lambda x: f"{100*x:.2f}%" if pd.notna(x) else "")
    return f'<div class="table-scroll">{formatted.to_html(index=False, border=0)}</div>'


def article(title, frame, percentage=(), description="", search=False):
    description = f"<p>{html.escape(description)}</p>" if description else ""
    filter_control = '<label>상품명 검색<input type="search" placeholder="예: 건전지"></label>' if search else ""
    return f"<article><h2>{html.escape(title)}</h2>{description}{filter_control}{rows_as_table(frame, percentage)}</article>"


def export(work):
    localization = pd.read_csv(work / "class_agnostic_per_product.csv")
    semantic = pd.read_csv(work / "multiclass_per_product.csv")
    path = work / "multiclass_confusion_matrix.csv"
    matrix = pd.read_csv(path, index_col=0)
    pairs = matrix.stack().rename("count").reset_index()
    pairs.columns = ["true_product", "predicted_product", "count"]
    wrong = pairs.loc[pairs.true_product.ne(pairs.predicted_product) & pairs['count'].gt(0)]
    wrong = wrong.sort_values(["count", "true_product", "predicted_product"], ascending=[False, True, True])
    wrong.to_csv(work / "multiclass_confusion_pairs.csv", index=False)
    wrong_product = wrong.loc[wrong.true_product.ne("<background>") & wrong.predicted_product.ne("<background>")]
    wrong_product.to_csv(work / "multiclass_wrong_product_pairs.csv", index=False)
    merged = localization.merge(semantic, on=["product", "images", "objects"], validate="one_to_one",
                                suffixes=("_localization", "_semantic"))
    merged.to_csv(work / "product_198_comparison.csv", index=False)
    merged.to_parquet(work / "product_198_comparison.parquet", index=False)
    for frame in (localization, semantic):
        if len(frame) != 198 or (frame.objects <= 0).any():
            raise ValueError("The complete product report requires 198 supported classes")
    if int(matrix.drop(index="<background>").to_numpy().sum()) != semantic.objects.sum():
        raise ValueError("The confusion matrix must account for every held object")
    supported = semantic['product'].tolist()
    held_matrix = matrix.loc[[*supported, "<background>"], [*supported, "<background>"]].copy()
    outside = matrix.columns.difference([*supported, "<background>"])
    held_matrix["<outside_holdout_taxonomy>"] = matrix.loc[held_matrix.index, outside].sum(axis=1)
    held_matrix.to_csv(work / "multiclass_confusion_matrix_198.csv")

    fields = ["product", "images", "objects", "precision", "recall", "f1", "ap50", "ap50_95"]
    pcts = fields[3:]
    aggregate = pd.read_csv(work / "aggregate.csv")
    groups = pd.read_csv(work / "packaging_surface_f1.csv")
    metric_fields = ["model", "classes", "images", "objects", "micro_f1", "macro_f1", "weighted_f1", "map50", "map50_95"]
    blocks = [article("종합 비교", aggregate[metric_fields], metric_fields[4:],
                      "단일 클래스는 정답 상품이 같은 이미지에 대한 위치 검출을 측정합니다. 다중 클래스는 위치와 상품명 일치를 함께 평가합니다."),
              article("단일 클래스 · 상품별 위치 검출", localization[fields], pcts, search=True),
              article("다중 클래스 · 상품별 이름과 위치 검출", semantic[fields], pcts, search=True)]
    for code, label in (("class_agnostic", "단일 클래스"), ("multiclass", "다중 클래스")):
        blocks.append(article(f"{label} F1 하위 10종", pd.read_csv(work / f"{code}_lowest10.csv")[fields], pcts,
                              "동률은 Recall, AP50, 상품명으로 정렬했습니다. 객체 20개 이상인 상품의 순위는 CSV에도 있습니다."))
    blocks += [article("포장과 국소 Depth 표면별 검출 F1", groups, ("precision", "recall", "f1"),
                       "포장 유형은 원본 주석, 표면 유형은 Depth 패치에서 추정한 지표입니다. 표면 그룹의 F1은 이미지 안 모든 객체를 평가합니다."),
               article("자주 혼동한 상품 이름 30쌍", wrong_product.head(30), description="행은 정답 상품이고 열은 예측 상품입니다."),
               '<article><h2>전체 수치 다운로드</h2><ul><li><a href="product_198_csv.zip">CSV 묶음</a></li>'
               '<li><a href="product_198_comparison.csv">198종 나란히 비교</a></li>'
               '<li><a href="multiclass_confusion_matrix_198.csv">다중 클래스 198종 혼동행렬</a></li></ul></article>']
    page = HTML.replace("{{", "{").replace("}}", "}").replace("{content}", "\n".join(blocks))
    (work / "product_198_report.html").write_text(page)
    with ZipFile(work / "product_198_csv.zip", "w", compression=ZIP_DEFLATED) as archive:
        for filename in ("aggregate.csv", "product_198_comparison.csv", "class_agnostic_per_product.csv",
                         "multiclass_per_product.csv", "class_agnostic_lowest10.csv", "multiclass_lowest10.csv",
                         "class_agnostic_lowest10_min20.csv", "multiclass_lowest10_min20.csv",
                         "multiclass_confusion_matrix.csv", "multiclass_confusion_matrix_198.csv", "multiclass_confusion_pairs.csv",
                         "multiclass_wrong_product_pairs.csv", "packaging_surface_f1.csv",
                         "packaging_surface_object_recall.csv", "surface_protocol.json"):
            archive.write(work / filename, filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    export(parser.parse_args().work)
