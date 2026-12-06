
from flask_wtf import FlaskForm
from flask_wtf.file import FileField, FileAllowed
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import InputRequired, Email, Length, EqualTo


class RegisterForm(FlaskForm):
    email = StringField(
        'Email',
        validators=[InputRequired(), Email()]
    )

    password = PasswordField(
        'Password',
        validators=[
            InputRequired(),
            Length(min=8, message='Password must be at least 8 characters.')
        ]
    )

    confirm_password = PasswordField('Confirm Password', validators=[InputRequired(), EqualTo('password', message='Passwords must match.')])

    submit = SubmitField('Create Account')


class LoginForm(FlaskForm):
    email = StringField(
        'Email',
        validators=[InputRequired(), Email()]
    )

    password = PasswordField(
        'Password',
        validators=[InputRequired()]
    )

    submit = SubmitField('Sign In')


class ProfileForm(FlaskForm):
    display_name = StringField(
        'Display Name',
        validators=[InputRequired(), Length(max=100)]
    )

    picture = FileField(
        'Profile Picture',
        validators=[
            FileAllowed(
                ['jpg', 'jpeg', 'png'],
                'Only .jpg, .jpeg, and .png images allowed.'
            )
        ]
    )

    submit = SubmitField('Update Profile')
