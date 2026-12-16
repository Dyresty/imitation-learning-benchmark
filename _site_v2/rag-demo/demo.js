const STEPS=[
["1. Ingest","Parse and chunk","PDFs become Markdown page by page, scans fall back to OCR. CORDIS projects are split into parent chunks of 4000 characters and child chunks of 800. Each child stores its parent text and metadata, then gets a bge-base embedding in Qdrant."],
["2. Retrieve","Dense and BM25 in parallel","The question goes to dense vector search (top 30) and to BM25 over title and chunk text (top 30). Embeddings catch paraphrases, BM25 catches exact tokens such as acronyms and grant numbers."],
["3. Fuse","Reciprocal Rank Fusion","Cosine similarity and BM25 scores live on different scales, so the two lists are merged by rank only: the sum of 1 / (60 + rank). No score normalisation and nothing to tune."],
["4. Rerank","Cross-encoder","A cross-encoder reads the question and each of the 30 fused candidates together, which is more precise than comparing embeddings. The top 5 children are kept and chunks below a score of 0.01 are dropped."],
["5. Answer","Grounded, cited, validated","Children are deduplicated by parent and the parent text goes to the LLM with a grounding prompt: answer only from the sources, cite [n] for every claim, otherwise use the fixed refusal sentence. Each answer is then checked for citations, source use and retrieval confidence, and flagged ones go to a review queue."]];
const T={all:"All 37 questions",lexical:"Lexical (6)",semantic:"Semantic (29)"};
const R={all:{dense:[.865,.946,.905],bm25:[.676,.919,.777],"hybrid (RRF)":[.838,.973,.899],"hybrid + rerank":[.892,.973,.937]},
lexical:{dense:[.667,.667,.667],bm25:[1,1,1],"hybrid (RRF)":[.667,1,.792],"hybrid + rerank":[1,1,1]},
semantic:{dense:[.897,1,.948],bm25:[.586,.897,.716],"hybrid (RRF)":[.862,.966,.914],"hybrid + rerank":[.862,.966,.920]}};
const M=["Hit@1","Hit@5","MRR"];
const READ={all:"Overall, hybrid plus rerank is best at rank 1 and in MRR. Hybrid alone has perfect Hit@10 but lets BM25 noise reach rank 1.",
lexical:"On acronyms and grant IDs dense search only finds 4 of 6 at rank 1, BM25 finds all 6, and hybrid plus rerank keeps that.",
semantic:"On paraphrased questions dense search is strongest, BM25 is weakest, and hybrid plus rerank does not beat dense at rank 1. This is why the reranker choice matters."};
let ty="all",mt=0;
const $=id=>document.getElementById(id);
function steps(i){$("steps").innerHTML=STEPS.map((s,k)=>`<button class="${k==i?"on":""}" data-k="${k}">${s[0]}</button>`).join("");
const s=STEPS[i];$("stepbox").innerHTML=`<h3>${s[1]}</h3><p>${s[2]}</p>`;
document.querySelectorAll("#steps button").forEach(b=>b.onclick=()=>steps(+b.dataset.k))}
steps(0);
function bars(){
$("ctrl").innerHTML=Object.keys(T).map(k=>`<button class="${k==ty?"on":""}" data-t="${k}">${T[k]}</button>`).join("")+"<span style='width:14px'></span>"+M.map((m,k)=>`<button class="${k==mt?"on":""}" data-m="${k}">${m}</button>`).join("");
const d=R[ty],vals=Object.entries(d).map(([n,v])=>[n,v[mt]]),best=Math.max(...vals.map(v=>v[1]));
$("bars").innerHTML=vals.map(([n,v])=>`<div class="bar ${v==best?"best":""}"><span>${n}</span><div class="tr"><div class="fl" data-w="${v*100}"></div></div><b>${v.toFixed(3)}</b></div>`).join("");
$("read").textContent=READ[ty];
requestAnimationFrame(()=>document.querySelectorAll("#bars .fl").forEach(e=>e.style.width=e.dataset.w+"%"));
document.querySelectorAll("#ctrl button").forEach(b=>b.onclick=()=>{if(b.dataset.t)ty=b.dataset.t;else mt=+b.dataset.m;bars()})}
bars();
const F=[["Base 3B",.757,.730],["Fine-tuned 3B",.892,.865],["gpt-4.1-mini",1,.973]];
$("ftbars").innerHTML="<p class='read' style='margin:0'>Answers with [n] citations</p>"+F.map(f=>`<div class="bar"><span>${f[0]}</span><div class="tr"><div class="fl" data-w="${f[1]*100}"></div></div><b>${f[1].toFixed(3)}</b></div>`).join("")+"<p class='read' style='margin:10px 0 0'>Cites a relevant document</p>"+F.map(f=>`<div class="bar"><span>${f[0]}</span><div class="tr"><div class="fl" data-w="${f[2]*100}"></div></div><b>${f[2].toFixed(3)}</b></div>`).join("");
new IntersectionObserver((es,o)=>es.forEach(e=>{if(e.isIntersecting){e.target.querySelectorAll(".fl").forEach(x=>x.style.width=x.dataset.w+"%");o.unobserve(e.target)}}),{threshold:.2}).observe($("ftbars"));
let qf="all";const QT={all:"All",semantic:"Semantic",lexical:"Lexical",metadata:"Metadata",out_of_scope:"Out of scope"};
function ql(){$("qctrl").innerHTML=Object.keys(QT).map(k=>`<button class="${k==qf?"on":""}" data-q="${k}">${QT[k]}</button>`).join("");
$("qlist").innerHTML=QS.filter(x=>qf=="all"||x.t==qf).map(x=>`<div class="q"><i>${QT[x.t]}</i><div>${x.q.replace(/</g,"&lt;")}</div><span>${x.id?"grant "+x.id:"must refuse"}</span></div>`).join("");
document.querySelectorAll("#qctrl button").forEach(b=>b.onclick=()=>{qf=b.dataset.q;ql()})}
ql();
