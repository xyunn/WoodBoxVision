"""Recreate the six visual examples in the V42 workbench report."""
import base64, csv, html
from visibility_diagnose import EXP,FOLDER,NEW,load,data,frame,observed_frame,project,np,cv2,json
TARGET=EXP/'ui_6'

# Selected for explanation only. The fitting and visibility code has no image IDs.
CASES=[
 (293,'box_21','标准框多圈进一条窄边','两版观测宽度都约 328 mm。模型宽 340 mm，每侧多约 6 mm。标称分离量仅 6.7 mm，低于 13.2 mm 容差，仍拒绝。'),
 (473,'box_01','高位邻箱挡住了视线','高位邻箱 #03 与目标的观测轮廓分离约 40 mm。红点在照片中压住右边，按真实 XYZ 俯视时已在框外。仅恢复位姿。'),
 (375,'box_10','鞋尖伸进了箱面上方','鞋尖对应的前景点全部落在板面范围内。若只在木箱掩膜中检查，这片遮挡会被漏掉。仍拒绝。'),
 (284,'box_07','通过了前一道尺寸检查','V40 的宽度约 315 mm，未达到 317.9 mm 下限。V41 的观测宽度约 329 mm，进入遮挡检查。V42 核实与 #09 分离，保留位姿。'),
 (352,'box_11','不能排除邻箱压边','观测轮廓仅分离 1.4 mm，标称轮廓沿分离轴有约 2.8 mm 交叠。部分前景点位于框内，仍拒绝。'),
 (389,'box_14','间距充分，抓取边仍看不全','高位邻箱 #15 的投影越过箱边。两块板面的观测分离量约 73 mm。挡住的一侧支撑偏弱，V42 仅恢复位姿。')]
def url(run,i,box,stage=9):
    return f'/?run={run}&amp;frame={i}&amp;box={box[4:]}&amp;stage={stage}'


def panel(i,box,title,text,meta):
    rec,payload=next((r,p) for r,p in data(i,meta[i]) if r['box']==box)
    xyz,im,pts,q,row,K,co,part,old,audit,review=payload
    new=next(x for x in load(TARGET/'frames'/rec['cam']/rec['frame']/'result.json')['instances'] if x['instance_id']==box)
    H,W=im.shape[:2]
    quad=np.asarray(row['body_corners'])
    prev=np.asarray(old['quad'])
    center=quad.mean(0)
    # Leave room for the immediately adjacent material, without warping the image.
    span=max(np.ptp(quad[:,0]),np.ptp(quad[:,1])*1.28)*1.22
    origin=np.clip(center-[span/2,span/2.56],0,[W-span,H-span/1.28])
    xy=lambda p:' '.join(f'{u:.1f},{v:.1f}' for u,v in p)
    fg=project(pts,K)
    # Work in actual camera mm. Rotate the board's two tangent directions to
    # match the up/right sense of the RGB image, without the perspective scale.
    c,R,half=frame(row)
    j=project(c+R[:,:2].T,K)-project(c,K)
    left,_,right=np.linalg.svd(j)
    screen=left@right
    corners=(np.asarray(row['body_corners_3d_mm'])-c)@R[:,:2]@screen
    # Use the same set of highlighted returns in both views. Subsample only context.
    cloud=xyz[::2,::2].reshape(-1,3)
    cloud=cloud[np.isfinite(cloud).all(1)&(cloud[:,2]>0)]
    local=(cloud-c)@R
    uv=local[:,:2]@screen
    scope=np.maximum(np.max(abs(corners),axis=0),np.max(abs(q[:,:2]@screen),axis=0))
    radius=max(scope[0],scope[1]*1.28)*1.15
    keep=(np.abs(uv[:,0])<radius)&(np.abs(uv[:,1])<radius/1.28)
    local=local[keep]
    uv=uv[keep]
    mat=(abs(local[:,2])<12)&np.all(abs(local[:,:2])<=half+1e-6,axis=1)
    def packed(points):
        p=np.rint(points*8).astype('<i2')
        return base64.b64encode(p.tobytes()).decode()
    X,Y=origin
    params=dict(radius=radius,box=corners.tolist(),bg=packed(uv[~mat]),face=packed(uv[mat]),
                high=packed(q[:,:2]@screen),rgb=packed(fg-origin),rgbWidth=span)
    label='仅位姿' if new['valid_pose_6d'] else '仍拒绝'
    status='pose' if new['valid_pose_6d'] else 'deny'
    oldratio=f"{rec['raw40']:.2%}" if rec['raw40'] is not None else ('未进入' if rec['previous']=='width_or_orientation_uncertain' else '未触发')
    a=f"""<article id="frame{i+1}"><header><b>第 {i+1} 帧　#{box[4:]}</b><span class="{status}">{label}</span></header><h3>{title}</h3>
    <div class="stack"><svg viewBox="{X} {Y} {span} {span/1.28}"><image href="/api/file/5/{i}/rgb.jpg" width="{W}" height="{H}"/>
    <polygon points="{xy(prev)}" fill="none" stroke="white" stroke-dasharray="4 3" stroke-width="1.2" vector-effect="non-scaling-stroke"/>
    <polygon points="{xy(quad)}" stroke="#12ebc4" stroke-width="1.6" vector-effect="non-scaling-stroke" fill="none"/></svg>
    <canvas class="imagepts" width="800" height="625"></canvas><div class="cap">RGB</div></div>
    <div class="stack"><canvas class="cloud" width="800" height="625"></canvas><div class="cap">点云俯视</div></div>
    <script class="values" type="application/json">{json.dumps(params,allow_nan=False)}</script>
    <div class="row"><span>V40　{oldratio}</span><b>V41　{rec['raw41']:.2%}</b></div>
    <p>{text}</p>
    <details><summary>查看测量与对照</summary><div class="measure">{rec['frame']}.jpg<br>最大连通区域 {rec['area_px']:,} / {rec['interior_px']:,} 像素<br>
    实测前景点 {len(pts):,} 个，标准框外 {int((np.abs(q[:,:2])>half).any(1).sum()):,} 个<br>
    同中心、同转角改用观测跨度，最大连续遮挡为 {rec['centered_observed']:.2%}。<br>白虚线表示 V40 的观测框，早期被拒绝时仅作诊断。</div></details>
    <nav><a href="{url(4,i,box,8 if oldratio=='未进入' else 9)}">V40</a><a href="{url(5,i,box)}">V41</a><a href="{url(6,i,box)}">V42 逐步点云 ↗</a></nav>
    </article>"""
    return a
STYLE="""<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1300px;padding:40px 40px 90px;font:16px/1.62 system-ui,'PingFang SC',sans-serif;font-variant-numeric:tabular-nums;color:#171b21}
a{color:#14645b;text-decoration-thickness:1px;text-underline-offset:4px}
header,.row,nav{display:flex;justify-content:space-between;align-items:center;gap:12px}h1{font-size:clamp(25px,3vw,36px);margin:24px 0 6px}h2{font-size:24px;margin:12px 0 5px}p{color:#474f56;margin:8px 0 14px}
h3{font-size:19px;margin:7px 0 12px}section{border-top:1px solid #ddd;margin-top:28px;padding-top:16px}
table{border-collapse:collapse;width:100%;margin:13px 0 16px;font-size:15px}
th,td{border-bottom:1px solid #e5e7e9;padding:10px 12px;text-align:right;white-space:nowrap}th{font-weight:500;color:#5c636b}
th:first-child,td:first-child{text-align:left;padding-left:0}
.wide{overflow-x:auto}.sub{color:#6c727a;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:24px 20px}
article{min-width:0;padding:15px;background:#f6f7f8;border-radius:16px;display:flex;flex-direction:column}
article header{font-size:16px}article p{font-size:15px;line-height:1.56;margin:4px 0 10px}
article span{font-size:14px} .pose,.deny{border-radius:8px;font-size:14px;padding:2px 9px;font-weight:550}
.pose{background:#dcf4ea;color:#075947}.deny{background:#fce7df;color:#9d3627}
.stack{position:relative;width:100%;border-radius:9px;margin-bottom:7px;overflow:hidden;aspect-ratio:1.28;background:#15212b}
.stack svg,.stack canvas{width:100%;height:100%;display:block}
.imagepts{position:absolute;inset:0;opacity:.67}.cap{position:absolute;top:8px;left:8px;font-size:12px;color:white;background:#091626bd;font-weight:500;padding:2px 8px;border-radius:5px}
nav{font-size:14px;justify-content:flex-start;gap:18px;border-top:1px solid #dfe2e5;padding-top:10px}article details{margin-top:auto}summary{cursor:pointer;color:#404955;font-size:14px;padding:6px 0 9px}
.measure{font-size:14px;color:#505964;padding-bottom:12px}
.row{margin-top:3px}.row span{color:#525865;font-size:15px}.legend{font-size:15px;color:#3b4248;margin:4px 0 16px;display:flex;flex-wrap:wrap;gap:8px 20px}
.legend span:before{display:inline-block;content:"";width:10px;height:10px;border-radius:50%;margin:0 6px 0 0;background:#ee5443}
.legend span:nth-child(2):before{background:#17b798}.legend span:nth-child(3):before{border:1px dashed #666;background:white}
@media(max-width:910px){.grid{grid-template-columns:1fr 1fr}body{padding:24px 18px}}@media(max-width:620px){.grid{grid-template-columns:1fr}header{flex-wrap:wrap}article{padding:13px}th,td{font-size:14px}}
</style>"""
PLOT="""<script>
function decode(v){const str=atob(v),bytes=new Uint8Array(str.length);for(let i=0;i<str.length;i++)bytes[i]=str.charCodeAt(i);return new Int16Array(bytes.buffer)}
function plot(ctx,bytes,col,r,scale,baseX,baseY){
 const pts=decode(bytes);ctx.fillStyle=col;
 for(let i=0;i<pts.length;i+=2){ctx.fillRect(baseX+pts[i]/8*scale-r/2,baseY+pts[i+1]/8*scale-r/2,r,r)}
}
for(const article of document.querySelectorAll('article')){
 const data=JSON.parse(article.querySelector('.values').textContent);
 const ctx=article.querySelector('.cloud').getContext('2d'),s=400/data.radius;
 ctx.fillStyle='#14212a';ctx.fillRect(0,0,800,625);
 plot(ctx,data.bg,'#546572',2.7,s,400,312.5);
 plot(ctx,data.face,'#90bfcb',3.4,s,400,312.5);
 ctx.beginPath();
 data.box.forEach(([x,y],i)=>ctx[i?'lineTo':'moveTo'](400+x*s,312.5+y*s));ctx.closePath();
 ctx.strokeStyle='#20f3c4';ctx.lineWidth=3.5;ctx.stroke();
 plot(ctx,data.high,'#ff604c',4.6,s,400,312.5);
 plot(article.querySelector('.imagepts').getContext('2d'),data.rgb,'#ff4c37',3.5,800/data.rgbWidth,0,0);
}
</script>"""


def report():
    stats=load(FOLDER/'stats.json')
    all_=stats['total'];cams=[('435Le',stats['435le']),('Femto Bolt',stats['FemtoBolt']),('合计',all_)]
    items=load(NEW/'manifest.json')['items']
    intro=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,">
<title>435Le 遮挡复核 · V40 至 V42</title>{STYLE}<header><b>WoodBox Vision　/　三维遮挡复核</b><a href="/?run=6">回到 V42 工作台</a></header>
<h1>遮挡拒绝为什么从 113 增至 276？</h1>
<p>两版使用相同的 500 帧和 7,289 个消歧后候选。V41 新增的 168 个遮挡拒绝中，89 个之前已经在尺寸、材料或画面边界检查中被拒绝，79 个此前有位姿。另有 5 个离开遮挡拒绝组。</p>
<div class="wide"><table><tr><th>相机</th><th>V40 遮挡拒绝</th><th>两版均因遮挡拒绝</th><th>原先在前序步骤拒绝</th><th>原先有位姿</th><th>V41 遮挡拒绝</th><th>V42 遮挡拒绝</th></tr>"""
    out=[intro]
    for title,s in cams:
        z=s['v40_to_41']
        out.append(f"""<tr><td>{title}</td><td>{s['blocked40']}</td><td>{z['retained']}</td><td>{z['entered']-z['from_pose']}</td><td>{z['from_pose']}</td><td>{s['blocked41']}</td><td>{s['blocked42']}</td></tr>""")
    out.append("""</table></div>
<p>435Le 贡献了 151 个净增。83 个原先没通过宽度或方向初筛的候选，这次走到了遮挡检查。另有 69 个原有位姿转为遮挡拒绝，其中 24 个原先有 A/B 参考点。</p>
<p>固定 340 × 390 mm 的模型能补出不可见区域，检查框也可能扩到邻箱。保持 V41 的中心和方向，只把宽长换回观测跨度，435Le 这 69 个候选里有 51 个回到 1.2% 以内。这是对遮挡面积的单项复算，不能据此确认都该通过。</p>
<section id="cases"><h2>435Le 实拍 · 同一批红点，两个视角</h2>
<div class="legend"><span>最大遮挡区域的实测点</span><span>340 × 390 mm 模型框</span><span>V40 观测框</span>上图沿相机视线，下图垂直箱面俯视</div>
<div class="grid">""")
    for case in CASES:
        out.append(panel(*case,items))
    out.append("""</div>
<p class="sub">图片为局部放大。俯视图按原始配对 PLY 的 XYZ 换算至箱面坐标，不使用 RGB 截图推算三维位置。灰蓝色为抽样场景，浅蓝色为靠近板面且落入模型的点。红点在两幅图上取自相同的实测回波，闭运算补入的像素不画成实测点。V40 前景占外接框不足 0.3% 时不计算最大连通区域，“未触发”不代表实测为零。</p></section>""")
    out.append(f"""<section><h2>V42 怎样复核投影遮挡</h2>
<p>超过 45 mm 的前景点仍按相同方式统计，连续遮挡上限仍为 1.2%。当高位邻箱能独立定位、两块板面的实测和标称轮廓都分开、且受挡边仍有材料支撑时，额外复核点云的实际归属。无法确认时保持拒绝。</p>
<details><summary>展开复核条件</summary><p>每一片超限连通区域均须有唯一高位邻箱顶面支持超过 50%。两种轮廓的平面分离量都需超过 12 mm 加箱高投影倾斜余量。前景实测点中至少 95% 要同时位于外扩 12 mm 后的两个目标轮廓之外。保留两框外扩范围内的前景后，最大连通占比不得超过 1.2%。</p>
<p>沿被挡边检查 25 处，每处向内 20、30、40 mm 取样，至少两点必须测到本箱材料，满足条件的位置至少占 72%。与其他未经证实分离的候选仍执行 2.5% 重叠限制。上述数值为工程门槛，尚无独立实测精度证明。</p></details>
<p>V41 到 V42 恢复了 {all_['pose_gained']} 个位姿，已发布的位姿与 A/B 参考点不变。恢复的候选不产生抓取参考点。单帧点云无法确认真实接触、夹具净空或受力。</p>
<div class="wide"><table><tr><th>相机</th><th>V40 位姿</th><th>V41 位姿</th><th>V42 位姿</th><th>V41 参考点对</th><th>V42 参考点对</th></tr>""")
    for title,s in cams:
        out.append(f"""<tr><td>{title}</td><td>{s['poses40']}</td><td>{s['poses41']}</td><td>{s['poses42']}</td><td>{s['refs41']}</td><td>{s['refs42']}</td></tr>""")
    out.append("""</table></div></section><section><h2>仅恢复位姿的候选</h2><div class="wide"><table><tr><th>435Le 帧号</th><th>箱号</th><th>高位邻箱</th><th>投影遮挡</th><th>外扩双框外</th><th>内侧材料支持</th><th>逐步分析</th></tr>""")
    for r in stats['changes']:
        if r['reason42']!='projection_reference_withheld':continue
        i,b=r['index'],r['box']
        out.append(f"""<tr><td>第 {i+1} 帧</td><td>#{b[4:]}</td><td>#{r['neighbor42'][4:]}</td><td>{r['raw42']:.2%}</td><td>{r['outside_ratio42']:.1%}</td><td>{r['board_support42']:.1%}</td><td><a href="{url(6,i,b)}">点云复核 ↗</a></td></tr>""")
    out.append('</table></div></section><p class="sub">按帧累计，同一木箱可能被多次计数。未训练新模型，未进行机械臂抓取试验。</p>'+PLOT+'</html>')
    path=TARGET/'field_report.html'
    tmp=path.with_suffix('.partial')
    tmp.write_text('\n'.join(out),encoding='utf-8')
    tmp.replace(path)

if __name__=='__main__':
    report()

