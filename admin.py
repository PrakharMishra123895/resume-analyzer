import os, hmac, time, secrets, json
from flask import Blueprint, render_template, request, session, redirect, url_for, abort, flash
from analyzer import enrich
admin = Blueprint('admin', __name__, url_prefix='/admin')
def register_admin(app, db):
    @admin.route('/login', methods=['GET','POST'])
    def login():
        if request.method == 'POST':
            username=os.getenv('ADMIN_USERNAME','')
            password=os.getenv('ADMIN_PASSWORD','')
            if not username or len(password)<10:
                flash('Configure ADMIN_USERNAME and ADMIN_PASSWORD (at least 10 characters) in .env and restart.')
            elif time.time()-session.get('admin_attempt',0)<2:
                flash('Wait before retrying.')
            else:
                session['admin_attempt']=time.time()
                user_ok=hmac.compare_digest(request.form.get('username','').encode(),username.encode())
                pass_ok=hmac.compare_digest(request.form.get('password','').encode(),password.encode())
                if user_ok and pass_ok:
                    session['manager']=True; session['csrf']=secrets.token_hex(24)
                    return redirect(url_for('admin.dashboard'))
                flash('Invalid username or password.')
        return render_template('admin_login.html')
    @admin.post('/logout')
    def logout():
        session.pop('manager',None); session['csrf']=secrets.token_hex(24)
        return redirect(url_for('admin.login'))
    @admin.get('/')
    def dashboard():
        if not session.get('manager'): return redirect(url_for('admin.login'))
        with db() as c: rows=c.execute('SELECT * FROM resumes WHERE shared=1 ORDER BY created DESC').fetchall()
        items=[]
        for row in rows:
            r=enrich(json.loads(row['result']))
            items.append(dict(row=dict(row),r=r))
        return render_template('admin.html',items=items,selected=sum(x['r']['screening_score']>=60 for x in items))
    @admin.post('/review/<rid>')
    def review(rid):
        if not session.get('manager'): abort(403)
        status=request.form.get('review')
        remarks=request.form.get('remarks','').strip()[:2000]
        if status not in ('Pending','Shortlisted','Not shortlisted'): abort(400)
        with db() as c:
            if not c.execute('UPDATE resumes SET review=?, remarks=?, reviewed_at=CURRENT_TIMESTAMP WHERE id=? AND shared=1',(status,remarks,rid)).rowcount: abort(404)
        return redirect(url_for('admin.dashboard'))
    app.register_blueprint(admin)
