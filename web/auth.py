"""API akun (register / login / logout) dan catatan belajar per pengguna.

    POST   /api/register      {name, email, password}  -> buat akun + langsung login
    POST   /api/login         {email, password}
    POST   /api/logout
    GET    /api/me            pengguna yang sedang login (401 kalau belum)
    GET    /api/study         daftar catatan belajar milik pengguna
    DELETE /api/study/{id}    hapus satu catatan
    DELETE /api/study         hapus semua catatan

Login disimpan sebagai cookie HttpOnly "focus_session".
"""
import re

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from web import db

COOKIE = "focus_session"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 6

router = APIRouter(prefix="/api")


class RegisterIn(BaseModel):
    name: str
    email: str
    password: str


class LoginIn(BaseModel):
    email: str
    password: str


def current_user(request: Request):
    user = db.user_for_token(request.cookies.get(COOKIE))
    if user is None:
        raise HTTPException(status_code=401, detail="Belum login")
    return user


def _login(response, user):
    token = db.create_session(user["id"])
    response.set_cookie(COOKIE, token, max_age=db.SESSION_DAYS * 86400, httponly=True, samesite="lax")
    return user


@router.post("/register")
def register(body: RegisterIn, response: Response):
    name, email = body.name.strip(), body.email.strip()
    if not name:
        raise HTTPException(400, "Nama wajib diisi")
    if len(name) > 60:
        raise HTTPException(400, "Nama maksimal 60 karakter")
    if not EMAIL_RE.match(email):
        raise HTTPException(400, "Format email tidak valid")
    if len(body.password) < MIN_PASSWORD:
        raise HTTPException(400, "Password minimal %d karakter" % MIN_PASSWORD)
    try:
        user = db.create_user(name, email, body.password)
    except db.EmailTaken:
        raise HTTPException(409, "Email sudah terdaftar, silakan login")
    return _login(response, user)


@router.post("/login")
def login(body: LoginIn, response: Response):
    user = db.authenticate(body.email, body.password)
    if user is None:
        raise HTTPException(401, "Email atau password salah")
    return _login(response, user)


@router.post("/logout")
def logout(request: Request, response: Response):
    db.delete_session(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE)
    return {"ok": True}


@router.get("/me")
def me(user=Depends(current_user)):
    return user


@router.get("/study")
def study_list(user=Depends(current_user)):
    return db.list_study(user["id"])


@router.delete("/study/{entry_id}")
def study_delete(entry_id: int, user=Depends(current_user)):
    if not db.delete_study(user["id"], entry_id):
        raise HTTPException(404, "Catatan tidak ditemukan")
    return {"ok": True}


@router.delete("/study")
def study_clear(user=Depends(current_user)):
    db.clear_study(user["id"])
    return {"ok": True}
