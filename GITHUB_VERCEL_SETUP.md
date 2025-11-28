# Quick Start: GitHub & Vercel Deployment

## What's Been Prepared

✅ **`.gitignore`** - Excludes unnecessary files from Git
✅ **`vercel.json`** - Vercel deployment configuration  
✅ **`runtime.txt`** - Python version specification
✅ **`.env.example`** - Template for environment variables
✅ **`DEPLOYMENT.md`** - Detailed deployment guide

---

## Quick Steps

### 1. Initialize Git & Push to GitHub (5 minutes)

```bash
cd c:\Users\ankit\Ajay_verma\gamma

# Initialize git
git init
git add .
git commit -m "Initial commit: BKBIET NLP Chatbot"

# Create repository on GitHub.com first, then:
git remote add origin https://github.com/YOUR_USERNAME/bkbiet-chatbot.git
git branch -M main
git push -u origin main
```

### 2. Deploy to Vercel (3 minutes)

1. Go to [vercel.com](https://vercel.com)
2. Sign in with GitHub
3. Click "New Project"
4. Select "Import Git Repository"
5. Choose `bkbiet-chatbot`
6. Add environment variables:
   - `FLASK_ENV=production`
   - `SECRET_KEY=<generate-secure-key>`
   - `ADMIN_USERNAME=admin`
   - `ADMIN_PASSWORD=<secure-password>`
7. Click "Deploy"

**Your chatbot will be live in ~2-3 minutes!**

---

## Project Structure

```
bkbiet-chatbot/
├── app.py                          # Flask application
├── chatbot_engine.py               # NLP engine
├── intents.json                    # Chatbot intents & responses
├── fees_data.json                  # Fee information
├── requirements.txt                # Python dependencies
├── vercel.json                     # Vercel config ✨
├── runtime.txt                     # Python version ✨
├── .gitignore                      # Git ignore rules ✨
├── .env.example                    # Environment template ✨
├── DEPLOYMENT.md                   # Detailed guide ✨
├── README.md                       # Project documentation
├── templates/
│   ├── index.html                  # Chat UI
│   ├── info.html                   # Info page
│   └── admin.html                  # Admin panel
├── static/
│   └── bkbietlogo.png              # College logo
└── Model files (trained ML models)
    ├── bkbiet_chatbot_model.h5
    ├── chatbot_classes.pkl
    ├── chatbot_words.pkl
    └── tfidf_vectorizer.pkl
```

---

## Important Files Created

| File | Purpose |
|------|---------|
| `.gitignore` | Prevents committing unnecessary files |
| `vercel.json` | Tells Vercel how to run the app |
| `runtime.txt` | Specifies Python 3.11.7 |
| `.env.example` | Shows required environment variables |
| `DEPLOYMENT.md` | Complete deployment instructions |

---

## Environment Variables

**Locally** (create `.env` file):
```
FLASK_ENV=development
FLASK_DEBUG=True
SECRET_KEY=your-secret-key
ADMIN_USERNAME=admin
ADMIN_PASSWORD=admin123
```

**On Vercel** (set in dashboard):
```
FLASK_ENV=production
SECRET_KEY=<secure-random-key>
ADMIN_USERNAME=admin
ADMIN_PASSWORD=<secure-password>
```

---

## Next Steps

1. **Create GitHub account** if you don't have one
2. **Create GitHub repository** named `bkbiet-chatbot`
3. **Push code** using commands above
4. **Sign up for Vercel** (free tier available)
5. **Connect GitHub** to Vercel
6. **Deploy** with one click!

---

## Support

- **Vercel Docs**: https://vercel.com/docs
- **Flask Deployment**: https://flask.palletsprojects.com/deployment/
- **GitHub Help**: https://docs.github.com

---

## Troubleshooting

**Q: How do I generate a secure SECRET_KEY?**
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

**Q: Can I use the free Vercel tier?**
A: Yes! Free tier includes 12-second execution timeout. For longer requests, upgrade to Pro.

**Q: How do I update the chatbot after deployment?**
A: Edit files locally, commit, push to GitHub. Vercel auto-deploys!

**Q: Where are the logs?**
A: Vercel Dashboard → Your Project → Deployments → Click deployment → Logs

---

**Ready to deploy? Start with Step 1 above!** 🚀
