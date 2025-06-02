# YouTube Shorts Niche Analyzer

A powerful Python-based web application that discovers viral, monetizable YouTube Shorts niches by analyzing faceless content with advanced filtering and AI-powered trend detection.

## 🚀 Features

- **Real-time YouTube Data Analysis**: Search and analyze recent YouTube Shorts using the YouTube Data API
- **AI-Powered Face Detection**: Filter faceless content using OpenCV for scalable content formats
- **NLP Content Clustering**: Group similar videos into actionable niches using spaCy and scikit-learn
- **Viral Score Calculation**: Advanced scoring algorithm based on views/day, engagement, and channel metrics
- **Interactive Web Interface**: Modern Flask-based UI with real-time progress tracking
- **Export Functionality**: Download results as CSV for further analysis
- **Responsive Design**: Bootstrap-powered dark theme interface

## 📊 How It Works

### 1. Data Collection
The application searches YouTube for recent Shorts (videos under 60 seconds) using multiple viral keywords:
- AI facts, psychology facts, science facts
- Life hacks, productivity tips, motivation
- Business shorts, money facts
- History facts, space facts, animal facts
- And many more trending categories

### 2. Performance Filtering
Videos are filtered based on strict viral criteria:
- **Minimum 50,000 views per day** (configurable)
- **Published within last 7 days** (configurable)
- **Channel age less than 30 days** (targets new channels)
- **Maximum 20 videos per channel** (focuses on newer creators)
- **Consistent upload frequency** (minimum 4 uploads/week)

### 3. Face Detection & Faceless Filtering
Using OpenCV's Haar cascade classifier:
- Analyzes video thumbnails for face presence
- Filters out channels with >10% face-containing thumbnails
- Ensures scalable, faceless content formats
- Configurable sensitivity thresholds

### 4. NLP Content Clustering
Advanced text processing using spaCy and scikit-learn:
- Extracts keywords from video titles and descriptions
- Uses TF-IDF vectorization for content similarity
- Performs K-means clustering to identify distinct niches
- Generates meaningful niche names from common terms

### 5. Viral Score Calculation
Composite scoring algorithm (0-100 scale):
- **Views per day** (40% weight): Daily view growth rate
- **Engagement ratio** (30% weight): Likes + comments / views
- **Channel newness** (20% weight): Newer channels score higher
- **Performance consistency** (10% weight): Average views per video

## 🛠️ Technical Architecture

### Backend Components

#### `app.py` - Flask Application Setup
```python
import os
import logging
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import DeclarativeBase

# Configure logging
logging.basicConfig(level=logging.DEBUG)

class Base(DeclarativeBase):
    pass

db = SQLAlchemy(model_class=Base)

# Create the app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key")
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get("DATABASE_URL", "sqlite:///youtube_analyzer.db")
```

#### `youtube_analyzer.py` - YouTube Data API Integration
```python
class YouTubeAnalyzer:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or Config.YOUTUBE_API_KEY
        self.base_url = "https://www.googleapis.com/youtube/v3"
        
    def search_shorts(self, query: str, days_back: int = 7, max_results: int = 50):
        # Calculate date range
        published_after = (datetime.utcnow() - timedelta(days=days_back)).isoformat() + 'Z'
        
        params = {
            'part': 'snippet',
            'q': query,
            'type': 'video',
            'videoDuration': 'short',  # Videos under 4 minutes
            'publishedAfter': published_after,
            'order': 'viewCount',
            'maxResults': max_results,
            'key': self.api_key
        }
        
        response = requests.get(f"{self.base_url}/search", params=params)
        return response.json()
```

#### `face_detector.py` - OpenCV Face Detection
```python
class FaceDetector:
    def __init__(self):
        self.cascade_path = self._get_cascade_path()
        self.face_cascade = cv2.CascadeClassifier(self.cascade_path)
    
    def detect_faces_in_url(self, image_url: str) -> Tuple[bool, float]:
        # Download image
        response = requests.get(image_url, timeout=10)
        image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        # Convert to grayscale and detect faces
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        
        has_face = len(faces) > 0
        confidence = min(1.0, (sum(w * h for (x, y, w, h) in faces) / (gray.shape[0] * gray.shape[1])) * 10)
        
        return has_face, confidence
```

#### `niche_analyzer.py` - NLP Content Clustering
```python
class NicheAnalyzer:
    def __init__(self):
        self.nlp = spacy.load('en_core_web_sm')
        
    def cluster_videos_by_content(self, videos_data: List[Dict]) -> Dict[str, List[Dict]]:
        # Prepare text data
        texts = [f"{video.get('title', '')} {video.get('description', '')}" for video in videos_data]
        
        # TF-IDF vectorization
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(texts)
        
        # K-means clustering
        n_clusters = min(10, max(2, len(videos_data) // 3))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(tfidf_matrix)
        
        # Group videos by cluster
        clusters = defaultdict(list)
        for i, label in enumerate(cluster_labels):
            clusters[f"cluster_{label}"].append(videos_data[i])
            
        return clusters
```

### Database Models

#### `models.py` - SQLAlchemy Data Models
```python
class AnalysisSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_name = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    parameters = db.Column(db.Text)  # JSON string of search parameters
    status = db.Column(db.String(50), default='pending')
    total_videos_analyzed = db.Column(db.Integer, default=0)
    total_channels_found = db.Column(db.Integer, default=0)
    total_niches_identified = db.Column(db.Integer, default=0)

class NicheResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('analysis_session.id'))
    niche_name = db.Column(db.String(200), nullable=False)
    total_videos = db.Column(db.Integer, default=0)
    avg_views_per_day = db.Column(db.Float, default=0.0)
    avg_engagement_ratio = db.Column(db.Float, default=0.0)
    viral_score = db.Column(db.Float, default=0.0)
    keywords = db.Column(db.Text)  # JSON array
    top_channels = db.Column(db.Text)  # JSON array
    top_videos = db.Column(db.Text)  # JSON array

class VideoData(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('analysis_session.id'))
    video_id = db.Column(db.String(100), nullable=False)
    title = db.Column(db.Text)
    channel_id = db.Column(db.String(100))
    view_count = db.Column(db.Integer, default=0)
    viral_score = db.Column(db.Float, default=0.0)
    has_face = db.Column(db.Boolean, default=False)
```

### Frontend Components

#### Bootstrap Dark Theme UI
```html
<!-- templates/base.html -->
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <link href="https://cdn.replit.com/agent/bootstrap-agent-dark-theme.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
```

#### Real-time Progress Tracking
```javascript
// static/js/app.js
function updateAnalysisStatus() {
    fetch(`/api/analysis_status/${sessionId}`)
        .then(response => response.json())
        .then(data => {
            // Update progress bar
            progressBar.style.width = `${data.progress}%`;
            statusText.textContent = data.current_status;
            
            // Reload if completed
            if (data.status === 'completed') {
                window.location.reload();
            }
        });
}

// Poll every 3 seconds
setInterval(updateAnalysisStatus, 3000);
```

## 🔧 Installation & Setup

### Prerequisites
- Python 3.11+
- YouTube Data API v3 key
- Optional: PostgreSQL for production

### Local Development Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd youtube-shorts-analyzer
```

2. **Install dependencies**
```bash
pip install flask flask-sqlalchemy gunicorn requests numpy opencv-python pandas scikit-learn spacy sqlalchemy werkzeug psycopg2-binary email-validator
```

3. **Download spaCy model**
```bash
python -m spacy download en_core_web_sm
```

4. **Set environment variables**
```bash
export YOUTUBE_API_KEY="your-youtube-api-key"
export DATABASE_URL="sqlite:///youtube_analyzer.db"
export SESSION_SECRET="your-secret-key"
```

5. **Run the application**
```bash
python main.py
```

### Getting YouTube Data API Key

1. Go to [Google Cloud Console](https://console.cloud.google.com)
2. Create a new project or select existing one
3. Enable YouTube Data API v3
4. Create credentials (API key)
5. Restrict the key to YouTube Data API v3 (optional but recommended)

### Configuration Options

#### `config.py` - Adjustable Parameters
```python
DEFAULT_PARAMS = {
    'max_duration_seconds': 60,         # YouTube Shorts limit
    'min_views_per_day': 50000,         # Viral threshold
    'min_monthly_views': 10000000,      # Channel performance
    'max_channel_videos': 20,           # New channel focus
    'max_channel_age_days': 30,         # Recent channels only
    'min_weekly_uploads': 4,            # Active uploaders
    'face_detection_threshold': 0.7,    # Face detection sensitivity
    'max_face_percentage': 10,          # Max faces per channel
    'faceless_only': True,              # Default faceless mode
    'max_results_per_query': 50         # API results limit
}
```

## 📈 Usage Guide

### 1. Starting an Analysis
1. Navigate to the dashboard
2. Click "Start New Analysis"
3. Configure parameters:
   - **Session Name**: Unique identifier for your analysis
   - **Search Query**: Optional specific keyword (leave empty for all)
   - **Time Range**: How far back to search (1-30 days)
   - **Filters**: Views/day, channel age, video count thresholds
   - **Face Detection**: Enable/disable faceless filtering

### 2. Monitoring Progress
- Real-time progress bar shows analysis status
- Current step display (searching, filtering, clustering)
- Estimated completion time
- Auto-refresh when complete

### 3. Analyzing Results
Results are ranked by viral score and show:
- **Niche Name**: AI-generated from content analysis
- **Performance Metrics**: Views/day, engagement ratio, viral score
- **Top Keywords**: Most common terms in the niche
- **Top Channels**: Best performing channels with links
- **Top Videos**: Highest scoring videos with direct YouTube links

### 4. Exporting Data
- CSV export includes all analyzed videos and metrics
- Niche summaries with performance data
- Channel information and statistics
- Video details with YouTube links

## 🚀 Deployment Options

### Vercel Deployment
```json
// vercel.json
{
  "version": 2,
  "builds": [{"src": "main.py", "use": "@vercel/python"}],
  "routes": [{"src": "/(.*)", "dest": "main.py"}],
  "env": {
    "YOUTUBE_API_KEY": "@youtube_api_key",
    "DATABASE_URL": "@database_url",
    "SESSION_SECRET": "@session_secret"
  }
}
```

### Heroku Deployment
```bash
# Create Procfile
echo "web: gunicorn main:app" > Procfile

# Deploy
heroku create your-app-name
heroku config:set YOUTUBE_API_KEY=your-key
heroku config:set SESSION_SECRET=your-secret
git push heroku main
```

### Docker Deployment
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY . .

RUN pip install -r requirements.txt
RUN python -m spacy download en_core_web_sm

EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "main:app"]
```

## 🔍 API Endpoints

### Core Routes
- `GET /` - Dashboard with recent sessions
- `GET /analyze` - Analysis configuration form
- `POST /analyze` - Start new analysis
- `GET /results/<session_id>` - View analysis results
- `GET /api/analysis_status/<session_id>` - Real-time status updates
- `GET /export_csv/<session_id>` - Download results as CSV
- `GET /sessions` - List all analysis sessions
- `DELETE /sessions/<session_id>` - Delete analysis session

### Background Processing
```python
def run_analysis(session_id: int, params: dict):
    """Background analysis execution"""
    try:
        # Initialize analyzers
        youtube_analyzer = YouTubeAnalyzer()
        face_detector = FaceDetector()
        niche_analyzer = NicheAnalyzer()
        
        # Search videos across multiple queries
        all_videos = []
        for query in search_queries:
            videos = youtube_analyzer.search_shorts(query, params['days_back'])
            all_videos.extend(videos)
        
        # Get detailed video statistics
        video_details = youtube_analyzer.get_video_details([v['video_id'] for v in all_videos])
        
        # Filter by performance criteria
        qualified_videos = []
        for video in all_videos:
            metrics = youtube_analyzer.calculate_viral_metrics(video_details[video['video_id']])
            if metrics['views_per_day'] >= params['min_views_per_day']:
                if params['faceless_only']:
                    has_face, confidence = face_detector.detect_faces_in_url(video['thumbnail_url'])
                    if has_face and confidence > params['face_detection_threshold']:
                        continue
                qualified_videos.append(video)
        
        # Cluster into niches
        niche_clusters = niche_analyzer.cluster_videos_by_content(qualified_videos)
        
        # Rank and save results
        ranked_niches = niche_analyzer.rank_niches(niche_clusters)
        save_results_to_database(session_id, ranked_niches)
        
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}")
        update_session_status(session_id, 'failed')
```

## 📊 Performance Metrics

### Viral Score Components
1. **Views Per Day** (40% weight)
   - ≥100K views/day: 40 points
   - ≥50K views/day: 30 points
   - ≥10K views/day: 20 points
   - ≥1K views/day: 10 points

2. **Engagement Ratio** (30% weight)
   - ≥10% engagement: 30 points
   - ≥5% engagement: 20 points
   - ≥2% engagement: 15 points
   - ≥1% engagement: 10 points

3. **Channel Age** (20% weight)
   - ≤30 days: 20 points
   - ≤90 days: 15 points
   - ≤180 days: 10 points
   - ≤365 days: 5 points

4. **Performance Consistency** (10% weight)
   - Based on average views per video across channel

### Filtering Criteria
- **Duration**: YouTube Shorts (≤60 seconds)
- **Recency**: Published within configurable timeframe
- **Performance**: Minimum daily view thresholds
- **Channel Quality**: New channels with consistent uploads
- **Face Detection**: Configurable faceless content filtering

## 🤖 AI & Machine Learning Features

### Natural Language Processing
- **spaCy Integration**: Advanced text processing and entity extraction
- **TF-IDF Vectorization**: Content similarity analysis
- **Keyword Extraction**: Automatic identification of trending terms
- **Content Clustering**: K-means algorithm for niche identification

### Computer Vision
- **Face Detection**: OpenCV Haar cascade classifier
- **Thumbnail Analysis**: Batch processing of video thumbnails
- **Confidence Scoring**: Quantified face presence measurement
- **Scalability Filtering**: Automatic faceless content identification

### Statistical Analysis
- **Performance Metrics**: Multi-dimensional scoring algorithms
- **Trend Detection**: Time-series analysis of video performance
- **Ranking Systems**: Weighted scoring for niche prioritization
- **Data Visualization**: Chart.js integration for metrics display

## 🔒 Security & Best Practices

### API Security
- Environment variable configuration for sensitive keys
- Rate limiting considerations for YouTube API
- Error handling for API failures
- Secure credential storage

### Data Privacy
- No personal data collection
- Public YouTube data only
- Configurable data retention
- GDPR-compliant data handling

### Performance Optimization
- Asynchronous background processing
- Database indexing for faster queries
- Caching strategies for repeated requests
- Batch API calls to minimize quota usage

## 🐛 Troubleshooting

### Common Issues

1. **YouTube API Quota Exceeded**
   - Reduce `max_results_per_query` parameter
   - Increase time intervals between analyses
   - Monitor quota usage in Google Cloud Console

2. **Face Detection Errors**
   - Ensure OpenCV is properly installed
   - Check internet connectivity for thumbnail downloads
   - Adjust face detection threshold

3. **spaCy Model Missing**
   ```bash
   python -m spacy download en_core_web_sm
   ```

4. **Database Connection Issues**
   - Verify DATABASE_URL format
   - Check database permissions
   - Ensure SQLAlchemy compatibility

### Logging & Debugging
```python
# Enable debug logging
logging.basicConfig(level=logging.DEBUG)

# Monitor API calls
logger.debug(f"API Request: {url} with params: {params}")

# Track analysis progress
logger.info(f"Found {len(videos)} videos for query: {query}")
```

## 🚀 Future Enhancements

### Planned Features
- **Real-time Monitoring**: Continuous trend tracking
- **Advanced Analytics**: Deeper statistical insights
- **Content Recommendations**: AI-powered niche suggestions
- **Multi-platform Support**: TikTok and Instagram Reels integration
- **Advanced Visualization**: Interactive charts and graphs
- **API Integration**: RESTful API for external tools
- **Mobile Optimization**: Responsive design improvements
- **User Authentication**: Multi-user support and saved analyses

### Scalability Improvements
- **Redis Caching**: Performance optimization
- **Celery Task Queue**: Better background processing
- **Database Sharding**: Handle larger datasets
- **CDN Integration**: Faster static asset delivery
- **Load Balancing**: Multi-instance deployment support

This comprehensive system provides a complete solution for discovering and analyzing viral YouTube Shorts niches, combining the power of the YouTube Data API, computer vision, natural language processing, and modern web development practices.