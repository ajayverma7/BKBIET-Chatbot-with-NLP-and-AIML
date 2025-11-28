# Deployment Guide - BKBIET Chatbot

## GitHub Setup

### 1. Initialize Git Repository
```bash
cd c:\Users\ankit\Ajay_verma\gamma
git init
git add .
git commit -m "Initial commit: BKBIET Chatbot with NLP"
```

### 2. Create GitHub Repository
- Go to [GitHub](https://github.com/new)
- Create a new repository named `bkbiet-chatbot`
- Do NOT initialize with README (we already have one)

### 3. Push to GitHub
```bash
git remote add origin https://github.com/YOUR_USERNAME/bkbiet-chatbot.git
git branch -M main
git push -u origin main
```

---

## Vercel Deployment

### Prerequisites
- Vercel account (sign up at [vercel.com](https://vercel.com))
- GitHub repository created above

### Step 1: Connect GitHub to Vercel
1. Go to [Vercel Dashboard](https://vercel.com/dashboard)
2. Click "New Project"
3. Select "Import Git Repository"
4. Search for `bkbiet-chatbot` and import it

### Step 2: Configure Environment Variables
In Vercel project settings, add:
```
FLASK_ENV=production
SECRET_KEY=<generate-a-secure-random-key>
ADMIN_USERNAME=admin
ADMIN_PASSWORD=<change-this-to-secure-password>
```

### Step 3: Deploy
- Vercel will automatically detect `vercel.json` configuration
- Click "Deploy"
- Your chatbot will be live at `https://your-project.vercel.app`

---

## Important Notes

### Model Files
The trained model files are included:
- `bkbiet_chatbot_model.h5` (14.9 MB)
- `chatbot_classes.pkl`
- `chatbot_words.pkl`
- `tfidf_vectorizer.pkl`

These are required for the chatbot to function. They are tracked in Git.

### Environment Variables
- Create a `.env` file locally (copy from `.env.example`)
- **Never commit `.env` to Git** (it's in `.gitignore`)
- Set environment variables in Vercel dashboard instead

### Performance Considerations
- First request may be slow due to model loading
- TensorFlow and transformer models are large (~200MB total)
- Vercel's free tier has 12-second timeout limit
- Consider upgrading to Pro for longer execution times if needed

### Troubleshooting

**Issue: Deployment timeout**
- Solution: Upgrade Vercel plan or optimize model loading

**Issue: Missing dependencies**
- Solution: Ensure all packages in `requirements.txt` are compatible with Python 3.11

**Issue: Static files not loading**
- Solution: Vercel automatically serves `/static` and `/templates` directories

---

## Local Development

### Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

### Access
- Local: `http://localhost:5000`
- Production: `https://your-project.vercel.app`

---

## Updating the Chatbot

### To update intents or responses:
1. Edit `intents.json`
2. Commit and push to GitHub
3. Vercel will automatically redeploy

### To retrain the model:
```bash
python train_model.py
git add bkbiet_chatbot_model.h5 chatbot_*.pkl tfidf_vectorizer.pkl
git commit -m "Update trained model"
git push
```

---

## Security Recommendations

1. **Change admin credentials** in production
2. **Use strong SECRET_KEY** (generate with `python -c "import secrets; print(secrets.token_hex(32))"`)
3. **Enable HTTPS** (Vercel does this automatically)
4. **Regularly update dependencies** for security patches
5. **Monitor logs** in Vercel dashboard for errors

---

## Support

For issues:
1. Check Vercel logs: Dashboard → Project → Deployments → Logs
2. Check local development: `python app.py`
3. Review error messages in browser console (F12)
