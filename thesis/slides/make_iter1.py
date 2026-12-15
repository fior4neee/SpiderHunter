N,G,M,O="#003070","#84B414","#5B6B80","#C05A00"
o=[]
def t(x,y,s,z=23,c=N,w=400,a="start"): o.append(f'<text x="{x}" y="{y}" font-size="{z}" fill="{c}" font-weight="{w}" text-anchor="{a}">{s}</text>')
def r(x,y,w,h,f="#fff",s=N,sw=2.5,d=""): o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{f}" stroke="{s}" stroke-width="{sw}" stroke-dasharray="{d}"/>')
def p(d,c=N): o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="4" marker-end="url(#{"g" if c==G else "n"})"/>')
sub=lambda a,b:f'{a}<tspan dy="6" font-size="16">{b}</tspan><tspan dy="-6">​</tspan>'
r(40,20,1820,600,"#F7F9FC",M,2.5,"10 8")
t(70,60,"1 rollout: mỗi bài toán chạy 8 rollout song song",25,M,600)
S=[("Giai đoạn 1","Xây dựng bộ nhớ dài hạn",["Câu hỏi bị ẨN","Khám phá CSDL và các tệp","Lưu kiến thức dạng quy trình","(vd. cách UNNEST trường lồng nhau)"]),
("Giai đoạn 2","Quản lý ngữ cảnh ngắn hạn",["Thấy câu hỏi + 4 tin nhắn gây nhiễu","Lọc nhiễu: Filter_context,","Summary_context","result.csv tạo ở đây sẽ bị xoá"]),
("Giai đoạn 3","Giải bài toán",["Nhận câu hỏi","Truy xuất bộ nhớ","Viết và chạy SQL","Đầu ra: result.csv"])]
for i,(a,b,l) in enumerate(S):
    x=70+630*i
    r(x,85,520,315); o.append(f'<path d="M{x},155 V99 a14,14 0 0 1 14,-14 H{x+506} a14,14 0 0 1 14,14 V155 Z" fill="{N}"/>')
    t(x+24,130,a,28,"#fff",700); t(x+496,129,"tối đa 30 bước",21,"#fff",400,"end")
    t(x+24,198,b,27,N,700)
    for j,s in enumerate(l):
        cont=(i==0 and j==3) or (i==1 and j==2)
        if not cont: o.append(f'<circle cx="{x+32}" cy="{237+j*42}" r="5" fill="{G}"/>')
        t(x+50,245+j*42,s,24,O if (i==0 and j==0) else N,700 if (i==0 and j==0) else 400)
for x,a,c in((590,"xoá",O),(1220,"giữ",N)):
    p(f"M{x+6},260 H{x+98}"); t(x+55,215,a,22,c,700,"middle"); t(x+55,241,"ngữ cảnh",20,c,400,"middle")
r(70,490,1780,100,"#EEF5DC",G,3)
t(960,532,f'Bộ nhớ dài hạn {sub("M","t")} (kho vector)',27,N,700,"middle")
t(960,568,"Lưu lại qua các giai đoạn; sau mỗi bài toán, mục mới được gộp vào kho cho bài toán tiếp theo",22,N,400,"middle")
p("M330,402 V482",G); t(350,453,"ghi: Add_memory",22)
p("M1590,488 V408",G); t(1610,453,"đọc: Retrieve_memory",22)
B=[("Phần thưởng",[f'R = 0,6 {sub("R","task")} + 0,2 {sub("R","ctx")}',f'+ 0,2 {sub("R","mem")} + điểm phạt']),
("Lợi thế (advantage)",[f'{sub("A","k")} = {sub("R","k")} − trung bình nhóm',"Bỏ qua nếu 8/8 đúng hoặc sai"]),
("Chọn 32 bước",["10 bước cuối giai đoạn 3","22 bước bộ nhớ / ngữ cảnh"]),
("Cập nhật LoRA",["GRPO, ε = 0,2, không dùng KL","2 bước tối ưu mỗi lần"]),
("Nạp adapter mới",["vào vLLM để lấy mẫu","cho bài toán tiếp theo"])]
t(240,664,"8 rollout",22,M,600)
p("M220,622 V692")
for i,(a,l) in enumerate(B):
    x=40+372*i; r(x,700,332,160,"#fff",N)
    t(x+18,742,a,25,N,700)
    for j,s in enumerate(l): t(x+18,786+j*38,s,21.5)
    if i<4: p(f"M{x+334},780 H{x+364}")
p("M1694,698 V630"); t(1674,664,"lặp lại với bài toán tiếp theo",22,M,600,"end")
mk="".join(f'<marker id="{i}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M0,0L10,5L0,10z" fill="{c}"/></marker>' for i,c in(("n",N),("g",G)))
open("iteration1.svg","w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1900 885" width="1900" height="885" font-family="Ubuntu Sans, Be Vietnam Pro, sans-serif"><defs>{mk}</defs><rect width="1900" height="885" fill="#fff"/>{"".join(o)}</svg>')
