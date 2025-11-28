# Production Deployment Checklist

## Before Deploying to Vercel

### Step 1: Generate Secure SECRET_KEY ✅
```bash
# Run this in your terminal
python -c "import secrets; print(secrets.token_hex(32))"
```
**Output example:** `a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0u1v2w3x4y5z6`

Save this value - you'll need it for Vercel.

---

### Step 2: Decide on Admin Credentials

**Option A: Keep Default (Easy, Less Secure)**
- Username: `admin`
- Password: `admin123`
- ⚠️ Not recommended for production

**Option B: Create Custom Credentials (Recommended)**
- Username: Something unique (e.g., `bkbiet_admin_2025`)
- Password: Strong password (e.g., `MySecure@Pass123!`)
- ✅ Recommended for production

---

### Step 3: Push to GitHub

```bash
cd c:\Users\ankit\Ajay_verma\gamma
git add .
git commit -m "Ready for production deployment"
git push origin main
```

---

### Step 4: Deploy to Vercel

1. Go to [vercel.com/dashboard](https://vercel.com/dashboard)
2. Click "New Project"
3. Select your `bkbiet-chatbot` repository
4. Click "Deploy"

---

### Step 5: Set Environment Variables in Vercel ⭐ IMPORTANT

After deployment, go to:
**Project Settings → Environment Variables**

Add these variables:

| Variable | Value | Example |
|----------|-------|---------|
| `FLASK_ENV` | `production` | `production` |
| `SECRET_KEY` | Your generated key | `a1b2c3d4e5f6g7h8...` |
| `ADMIN_USERNAME` | Your chosen username | `bkbiet_admin_2025` |
| `ADMIN_PASSWORD` | Your chosen password | `MySecure@Pass123!` |

**⚠️ CRITICAL:** Without these, your app will use default values!

---

## Timeline

### Local Development (Now)
- ✅ Keep `.env` with default values
- ✅ Test locally with `python app.py`
- ✅ No need to change anything

### Before First Upload to GitHub
- ✅ Make sure `.env` is in `.gitignore` (it is!)
- ✅ Commit all code
- ✅ Push to GitHub

### After Deploying to Vercel
- ✅ Generate new `SECRET_KEY`
- ✅ Set environment variables in Vercel dashboard
- ✅ Test login at `https://your-project.vercel.app/admin/login`

---

## Quick Reference

### Development (Local Machine)
```
.env file (local only)
↓
app.py reads from .env
↓
Uses default values
```

### Production (Vercel)
```
Vercel Dashboard → Environment Variables
↓
app.py reads from Vercel
↓
Uses secure production values
```

---

## Testing After Deployment

1. **Test Chatbot:** `https://your-project.vercel.app/`
2. **Test Admin Login:** `https://your-project.vercel.app/admin/login`
3. **Login with credentials** you set in Vercel
4. **Access Admin Panel:** `https://your-project.vercel.app/admin`

---

## Common Issues

**Q: Login not working after deployment?**
- A: Check that `ADMIN_USERNAME` and `ADMIN_PASSWORD` are set in Vercel dashboard

**Q: Session expires immediately?**
- A: Check that `SECRET_KEY` is set in Vercel dashboard

**Q: Can't remember what I set?**
- A: Go to Vercel Dashboard → Project Settings → Environment Variables (you can see them there)

---

## Summary

| When | What | Where |
|------|------|-------|
| **Now (Local)** | Keep defaults | `.env` file |
| **Before Upload** | Nothing to do | Code is ready |
| **After Deploy** | Set 4 variables | Vercel Dashboard |

**You don't need to change anything right now!** Just follow this checklist when you deploy to Vercel. 🚀
