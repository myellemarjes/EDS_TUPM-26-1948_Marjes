from __future__ import annotations
import os
from pathlib import Path
from flask import Flask, render_template, redirect, url_for, request, flash, send_from_directory, abort
from flask_login import LoginManager, login_user, login_required, logout_user, current_user
from flask_wtf.csrf import CSRFProtect
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from forms import RegisterForm, LoginForm, ProfileForm
from models import db, User
from analysis.pipeline import run_pipeline, OUTPUT_DIR, STATIC_DIR, ANIMATION_DIR, TABLE_DIR

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
app.config.update(
    SECRET_KEY=os.environ.get('SECRET_KEY', 'dev-only-change-me-before-deployment'),
    SQLALCHEMY_DATABASE_URI='sqlite:///' + str(BASE_DIR / 'instance' / 'app.db'),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    UPLOAD_FOLDER=str(BASE_DIR / 'static' / 'uploads'),
    MAX_CONTENT_LENGTH=2*1024*1024,
)
(BASE_DIR/'instance').mkdir(exist_ok=True)
Path(app.config['UPLOAD_FOLDER']).mkdir(parents=True, exist_ok=True)
db.init_app(app)
csrf = CSRFProtect(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please sign in to access the research dashboard.'
login_manager.login_message_category = 'error'

PIPELINE_RESULT = None

@login_manager.user_loader
def load_user(user_id):
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None

def get_results(force=False):
    global PIPELINE_RESULT
    if force or PIPELINE_RESULT is None:
        PIPELINE_RESULT = run_pipeline()
    return PIPELINE_RESULT

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/register', methods=['GET','POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    form = RegisterForm()
    if form.validate_on_submit():
        email = form.email.data.strip().lower()
        if User.query.filter_by(email=email).first():
            flash('That email is already registered.', 'error')
        else:
            user = User(email=email, password=generate_password_hash(form.password.data), role='viewer')
            db.session.add(user); db.session.commit()
            flash('Registration successful. Please sign in.', 'success')
            return redirect(url_for('login'))
    return render_template('register.html', form=form)

@app.route('/login', methods=['GET','POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data.strip().lower()).first()
        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            flash('You have signed in successfully.', 'success')
            next_page = request.args.get('next')
            # Only allow local relative redirects.
            if next_page and next_page.startswith('/') and not next_page.startswith('//'):
                return redirect(next_page)
            return redirect(url_for('dashboard'))
        flash('Invalid email or password.', 'error')
    return render_template('login.html', form=form)

@app.route('/logout', methods=['POST'])
@login_required
def logout():
    logout_user()
    flash('You have been signed out successfully.', 'success')
    return redirect(url_for('logout_confirmation'))

@app.route('/logout-confirmation')
def logout_confirmation():
    return render_template('logout.html')

@app.route('/profile', methods=['GET','POST'])
@login_required
def profile():
    form = ProfileForm()
    if form.validate_on_submit():
        current_user.display_name = form.display_name.data
        upload = form.picture.data
        if upload and upload.filename:
            ext = upload.filename.rsplit('.',1)[-1].lower()
            if ext not in {'jpg','jpeg','png'} or upload.mimetype not in {'image/jpeg','image/png'}:
                flash('Use a valid JPG or PNG image.', 'error')
                return redirect(url_for('profile'))
            filename = f'user{current_user.id}_{secure_filename(upload.filename)}'
            upload.save(Path(app.config['UPLOAD_FOLDER'])/filename)
            current_user.image_filename = filename
        db.session.commit(); flash('Profile updated.', 'success')
        return redirect(url_for('profile'))
    if request.method == 'GET': form.display_name.data = current_user.display_name
    return render_template('profile.html', form=form)

@app.route('/dashboard')
@login_required
def dashboard():
    try:
        result = get_results()
        return render_template('students.html', result=result)
    except (OSError, ValueError, KeyError) as exc:
        app.logger.exception('Dashboard analysis failed')
        flash(f'Analysis could not be loaded: {exc}', 'error')
        return render_template('students.html', result=None)

@app.route('/analysis')
@login_required
def analysis():
    try:
        result = get_results()
        return render_template('analysis.html', result=result)
    except (OSError, ValueError, KeyError) as exc:
        app.logger.exception('Analysis page failed')
        flash(f'Analysis could not be displayed: {exc}', 'error')
        return redirect(url_for('dashboard'))

@app.route('/dataset')
@login_required
def dataset():
    try:
        result = get_results()
        return render_template('dataset.html', result=result)
    except (OSError, ValueError, KeyError) as exc:
        flash(f'Dataset preview unavailable: {exc}', 'error')
        return redirect(url_for('dashboard'))

@app.route('/animations')
@login_required
def animations():
    result = get_results()
    return render_template('animations.html', metrics=result['metrics'], group_results=result['metrics']['group_results'])

@app.route('/run-analysis', methods=['POST'])
@login_required
def refresh_analysis():
    try:
        result = get_results(force=True)
        flash(f"Analysis regenerated from {result['model']['test_records']} test records.", 'success')
    except (OSError, ValueError, KeyError) as exc:
        app.logger.exception('Pipeline regeneration failed')
        flash(f'Pipeline failed: {exc}', 'error')
    return redirect(request.referrer if request.referrer and request.referrer.startswith('/') else url_for('dashboard'))

@app.route('/outputs/static/<path:filename>')
@login_required
def protected_static_output(filename):
    if filename not in {p.name for p in STATIC_DIR.glob('*.png')}:
        abort(404)
    return send_from_directory(STATIC_DIR, filename, as_attachment=False)

@app.route('/outputs/animations/<path:filename>')
@login_required
def protected_animation_output(filename):
    if filename not in {p.name for p in ANIMATION_DIR.glob('*.html')}:
        abort(404)
    return send_from_directory(ANIMATION_DIR, filename, as_attachment=False)

@app.route('/outputs/download/<path:filename>')
@login_required
def download_output(filename):
    allowed = {'cleaned_filtered_data.csv','test_predictions.csv','analysis_results.json'}
    locations = {'cleaned_filtered_data.csv': OUTPUT_DIR, 'test_predictions.csv': OUTPUT_DIR,
                 'analysis_results.json': TABLE_DIR}
    if filename not in allowed or not (locations[filename]/filename).exists(): abort(404)
    return send_from_directory(locations[filename], filename, as_attachment=True)

with app.app_context():
    db.create_all()

if __name__ == '__main__':
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1')
