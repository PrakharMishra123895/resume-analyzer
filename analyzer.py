import re
import fitz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Courses import ds_course, web_course, android_course, ios_course, uiux_course
ROLES={'Data Science':['Python','SQL','Machine Learning','Pandas','NumPy','Statistics','Power BI','TensorFlow','Scikit-learn','Tableau','R','PyTorch'],'Web Development':['HTML','CSS','JavaScript','React','Flask','Django','Node.js','TypeScript','REST API','Git'],'Android Development':['Android','Kotlin','Java','Flutter','SQLite'],'iOS Development':['Swift','iOS','Xcode','Objective-C'],'UI/UX Design':['Figma','Prototyping','Wireframes','User Research','Adobe XD'],'Cloud / DevOps':['AWS','Azure','Docker','Kubernetes','Linux','Terraform','CI/CD'],'Business / Finance':['Excel','Accounting','Financial Modeling','Project Management','Communication','Marketing','Sales']}
COURSES=dict(zip(list(ROLES)[:5],[ds_course,web_course,android_course,ios_course,uiux_course]))
SKILLS=sorted(set(sum(ROLES.values(),[])+['NLP','Deep Learning','GitHub','MongoDB','MySQL','PostgreSQL','C++','C#','Data Analysis','Data Visualization','Leadership','Agile','Spark','Hadoop','FastAPI','Streamlit','Problem Solving']))
def contains(text,word): return bool(re.search(r'(?<![\w])'+re.escape(word)+r'(?![\w])',text,re.I))
JOB_PROFILES = {
    'Data Analyst': ['Python','SQL','Excel','Power BI','Tableau','Pandas','Data Visualization'],
    'Data Scientist': ['Python','SQL','Statistics','Machine Learning','Pandas','NumPy','Scikit-learn'],
    'Machine Learning Engineer': ['Python','Machine Learning','Deep Learning','TensorFlow','PyTorch','Docker','Git'],
    'Python Developer': ['Python','Flask','Django','FastAPI','SQL','Git','REST API'],
    'Business Analyst': ['Excel','SQL','Power BI','Communication','Data Analysis','Project Management'],
    **{k:v for k,v in ROLES.items() if k != 'Data Science'}
}
SKILLS = sorted(set(SKILLS + sum(JOB_PROFILES.values(), [])))

JOB_PROFILES.update({
    'Software Developer':['Data Structures','Algorithms','OOP','Git','SQL','Software Development'],
    'Software Engineer':['Data Structures','Algorithms','OOP','System Design','Git','Software Testing'],
    'Java Developer':['Java','Spring Boot','Hibernate','SQL','OOP','Maven','Git'],
    'Frontend Developer':['HTML','CSS','JavaScript','React','TypeScript','Git'],
    'Backend Developer':['REST API','SQL','Node.js','Python','Docker','Git'],
    'Full Stack Developer':['HTML','CSS','JavaScript','React','Node.js','MongoDB','REST API','Git'],
    'AI Engineer':['Python','Machine Learning','Deep Learning','NLP','LLM','Generative AI'],
    'Data Engineer':['Python','SQL','Spark','Hadoop','ETL','AWS','Data Warehousing'],
    'Cybersecurity Analyst':['Networking','Linux','Cybersecurity','Network Security','Cryptography'],
    'Software Testing Engineer':['Software Testing','Selenium','Manual Testing','Automation Testing','Postman'],
    'HR Executive':['Recruitment','Talent Acquisition','Communication','HR Management','Employee Relations'],
    'Digital Marketing Executive':['SEO','SEM','Google Analytics','Social Media Marketing','Content Marketing'],
    'Financial Analyst':['Excel','Accounting','Financial Modeling','Statistics','Power BI'],
    'Project Manager':['Project Management','Leadership','Communication','Agile','Scrum','Risk Management']
})
ROLES.update({'Software Development':JOB_PROFILES['Software Developer'], 'Cybersecurity':JOB_PROFILES['Cybersecurity Analyst'], 'Human Resources':JOB_PROFILES['HR Executive'], 'Digital Marketing':JOB_PROFILES['Digital Marketing Executive']})
SKILLS=sorted(set(SKILLS+sum(JOB_PROFILES.values(),[])))
ALIASES={'Data Structures':['DSA'],'Algorithms':['DSA'],'OOP':['Object Oriented Programming','OOPS'],'Machine Learning':['ML'],'NLP':['Natural Language Processing'],'Scikit-learn':['sklearn'],'JavaScript':['JS'],'REST API':['RESTful API','REST APIs'],'AWS':['Amazon Web Services'],'LLM':['LLMs','Large Language Models'],'Generative AI':['GenAI']}
def contains(text,word):
    return any(re.search(r'(?<![\w])'+re.escape(v)+r'(?![\w])',text,0 if v=='R' else re.I) for v in [word]+ALIASES.get(word,[]))

def detect_name(text, header_lines=None):
    excluded=r"\b(resume|curriculum|vitae|developer|engineer|analyst|student|education|profile|university|college|institute|school|science|skills|experience|projects|contact|summary|objective|linkedin|github|kanpur|india|technology|technologies|certifications|intern|manager|consultant|professional|address|email|phone|portfolio|mathematics|research|department|analytics|solutions|services|limited|ltd|pvt|inc|corporation|company|software|systems|training)\b"
    def candidate(line):
        line=re.sub(r'^\s*(?:name|candidate name)\s*[:–-]\s*','',line,flags=re.I)
        line=re.split(r'\s*[|•]\s*|\s+[–—-]\s+|\s*\(',line)[0].strip()
        line=re.sub(r'\s+(?:data scientist|data analyst|software engineer|developer|student)\b.*$', '', line, flags=re.I)
        line=re.sub(r'\s+',' ',line)
        if not 2<=len(line.split())<=5 or len(line)>65 or re.search(excluded,line,re.I): return None
        if not all(c.isalpha() or c in " .'-’" for c in line): return None
        if any(len(w.strip('.'))<2 for w in line.split()): return None
        return line.title() if line.isupper() else line
    if header_lines:
        for line in header_lines:
            name=candidate(line)
            if name: return name
        return 'Not detected'
    for line in [x.strip() for x in text.splitlines() if x.strip()][:8]:
        if re.search(r'^\s*(skills|education|experience|summary|projects|certifications)\s*$',line,re.I): break
        name=candidate(line)
        if name: return name
    return 'Not detected'

def pdf_header_lines(page):
    rows=[]
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            spans=line.get('spans',[])
            if not spans: continue
            y=line['bbox'][1]
            if y>page.rect.height*0.24: continue
            value=' '.join(x['text'] for x in spans).strip()
            if value: rows.append((y,max(x['size'] for x in spans),value))
    rows.sort(key=lambda x:x[0])
    for y,size,value in rows:
        if re.search(r'^\s*(skills|education|experience|summary|professional summary|projects|certifications)\s*$',value,re.I):
            rows=[r for r in rows if r[0]<y]; break
    return [r[2] for r in sorted(rows,key=lambda r:(-r[1],r[0]))]

def general_metrics(text, sections, skills, pages):
    # Resume quality only: personal details entered in the form never affect score.
    lines=list(dict.fromkeys(x.strip().lower() for x in text.splitlines() if x.strip()))
    actions=r'\b(developed|built|implemented|designed|created|analy[sz]ed|trained|optimized|improved|managed|led|deployed|automated|reduced|increased|achieved|conducted|evaluated|integrated|delivered|tested|organized|coordinated|maintained|performed)\b'
    evidence=[x for x in lines if re.search(actions,x,re.I) and len(x.split())>=5]
    quantified=[x for x in evidence if re.search(r'\d+(?:\.\d+)?\s*(?:%|users|records|samples|hours|customers|participants|projects|rows|clients)',x,re.I)]
    density=len(set(re.findall(r'\b\w+\b',text.lower())))/max(1,pages)
    checks={
        'Core sections':round(100*sum(bool(sections.get(k)) for k in ['Education','Skills','Experience / Projects'])/3),
        'Readable text':round(100*min(1,density/100)),
        'Experience / project evidence':round(100*min(1,len(evidence)/max(3,2*pages))),
        'Measurable achievements':round(100*min(1,len(quantified)/max(2,pages))),
        'Skills demonstrated in work':round(100*len({k for k in skills if any(contains(x,k) for x in evidence)})/max(1,len(set(skills))))
    }
    weights=[25,20,25,10,20]
    return round(sum(v*w for v,w in zip(checks.values(),weights))/100),checks

def enrich(r):
    r.setdefault('name','Not detected')
    detected = {s for s in SKILLS if contains(r['text'],s)}
    r['skills']=sorted(detected)
    r['ats'], r['ats_metrics']=general_metrics(r['text'],r['sections'],r['skills'],r['pages'])
    if r.get('required'):
        r['matched']=[s for s in r['required'] if contains(r['text'],s)]
        r['missing']=[s for s in r['required'] if s not in r['matched']]
        r['coverage']=round(100*len(r['matched'])/len(r['required']),1)
        r['score']=round(.8*r['coverage']+.2*r['ats'])
    elif r.get('similarity') is not None:
        r['score']=None
    r['screening_score']=r['score'] if r.get('score') is not None else r['ats']
    roles=[]
    for name, required in JOB_PROFILES.items():
        matched=[s for s in required if s in detected]
        if matched:
            roles.append(dict(name=name,score=round(100*len(matched)/len(required)),matched=matched,missing=[s for s in required if s not in detected]))
    r['job_roles']=sorted(roles,key=lambda x:(x['score'],len(x['matched'])),reverse=True)[:5]
    best=r['job_roles'][0] if r['job_roles'] else None
    r['comparison_role']='Provided job requirements' if r.get('required') else (best['name'] if best else 'No recognized role')
    if not r.get('required'):
        r['matched']=best['matched'] if best else []
        r['missing']=best['missing'] if best else []
    r['recommended']=list(r['missing'])
    if not r['recommended'] and best:
        r['recommended']=list(dict.fromkeys(s for job in r['job_roles'][1:] for s in job['missing']))[:5]
    r['screening']='Selected' if r['screening_score']>=60 else 'Not Selected'
    r['tips']=list(dict.fromkeys(r['tips']+[f'{k}: {v}% — review this area.' for k,v in r['ats_metrics'].items() if v<75]))
    return r

def analyze(path,jd='',extra=''):
    with fitz.open(path) as doc:
        if doc.needs_pass: raise ValueError('Password-protected PDF is not supported.')
        pages=len(doc); header=pdf_header_lines(doc[0]) if pages else []; text='\n'.join(p.get_text(sort=True) for p in doc)
    if len(text.strip())<30: raise ValueError('No readable text found. Upload a text-based PDF; scanned PDFs require OCR.')
    lines=[x.strip() for x in text.splitlines() if x.strip()]; email=re.search(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',text); phone=re.search(r'(?<!\d)(?:\+?\d[\d ()-]{8,15}\d)(?!\d)',text)
    name=detect_name(text, header)
    skills=[s for s in SKILLS if contains(text,s)]; role=max(ROLES,key=lambda r:len(set(skills)&set(ROLES[r]))); role=role if set(skills)&set(ROLES[role]) else 'Undetermined'
    required=sorted(set([s for s in SKILLS if contains(jd,s)]+[s.strip() for s in extra.split(',') if s.strip()])) if jd.strip() or extra.strip() else []
    matched=[s for s in required if contains(text,s)]; missing=[s for s in required if s not in matched]
    sections={k:bool(re.search(v,text,re.I)) for k,v in {'Education':r'education|academic qualifications','Skills':r'\bskills\b|technical competencies','Experience / Projects':r'experience|projects|internship','Contact details':r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}','Achievements / Certifications':r'achievements|certifications|awards'}.items()}
    quality=round(100*sum(sections.values())/len(sections)); sim=None
    if jd.strip():
        try:
            vectors=TfidfVectorizer(stop_words='english',ngram_range=(1,2)).fit_transform([text,jd]); sim=round(100*float(cosine_similarity(vectors[0],vectors[1])[0,0]),1)
        except ValueError: sim=0
    coverage=round(100*len(matched)/len(required),1) if required else None
    metrics=[(coverage,50),(sim,35),(quality,15)] if jd.strip() or required else []
    active=[(v,w) for v,w in metrics if v is not None]; score=round(sum(v*w for v,w in active)/sum(w for v,w in active)) if active and (coverage is not None or sim is not None) else None
    tips=['Add or clearly label '+k.lower()+'.' for k,v in sections.items() if not v]+(['Review missing skills; include only those you actually possess.'] if missing else [])+['Use measurable outcomes and clear action verbs. Verify extracted details against the original PDF.']
    education=[x for x in lines if re.search(r'\b(?:B\.?Tech|M\.?Tech|B\.?Sc|M\.?Sc|BS.MS|MBA|Bachelor|Master|University|College|CGPA)\b',x,re.I)][:6]
    return dict(name=name,email=email.group() if email else 'Not detected',phone=phone.group() if phone else 'Not detected',education=education,pages=pages,skills=skills,role=role,required=required,matched=matched,missing=missing,quality=quality,similarity=sim,coverage=coverage,score=score,sections=sections,tips=tips,courses=COURSES.get(role,[])[:3],recommended=[s for s in ROLES.get(role,[]) if s not in skills],text=text)
