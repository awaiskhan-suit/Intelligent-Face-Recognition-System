# Intelligent Face Recognition System

An AI-powered **Intelligent Face Recognition System** developed using Python, Artificial Intelligence, and Computer Vision, with **FastAPI integration** for backend services and communication between system components.

The system provides an automated biometric identification solution that enables administrators to register individuals, perform real-time face recognition through a webcam, identify authorized and unauthorized persons, and manage registered facial records through an intuitive interface.

## Core Modules

### 1. Dashboard
Provides a centralized overview of system activities and recognition statistics:
- Total Registered Faces.
- Today's Registered Faces.
- Authorized and Unauthorized Recognition Counts.
- Face Registration and Scanning Summary through bar charts.
- Daily Webcam Scanning Activity through bar charts.
- Recent Face Scanning Records.

### 2. Face Registration
Allows administrators to register individuals by uploading their photographs. The system processes facial information, generates biometric facial embeddings, and stores registered face data for future recognition.

### 3. Real-Time Face Recognition
Uses a live webcam to detect and recognize individuals automatically.
- Real-time face detection and recognition.
- Facial similarity comparison.
- Green visual indicator for authorized individuals.
- Red visual indicator for unauthorized individuals.
- Recognition status displayed directly on the webcam feed.
- Recording of face scanning activities.

### 4. Image Gallery
Provides centralized management of registered facial records:
- View registered individuals and their photographs.
- Search registered face records.
- View stored facial images.
- Delete registered records and associated photographs.

### 5. System Settings
Allows administrators to configure important system parameters:
- Similarity Threshold.
- Recognition History Retention.
- Maximum Image Upload Size.

## Technology Stack

- **Programming Language:** Python
- **Artificial Intelligence:** AI and Machine Learning
- **Computer Vision:** OpenCV
- **Backend Framework:** FastAPI
- **Face Recognition:** Facial Detection and Embedding-Based Recognition
- **Data Processing:** NumPy
- **API Integration:** RESTful APIs

## Key Features
- AI-powered biometric face recognition.
- FastAPI-based backend integration.
- Computer Vision-based face detection.
- Real-time webcam monitoring.
- Automated authorized and unauthorized identification.
- Facial image registration and management.
- Interactive analytics dashboard.
- Recognition activity tracking.
- Configurable recognition settings.
- Centralized facial record management.

## Project Objective

The primary objective of this project is to develop an intelligent biometric security solution that combines Artificial Intelligence, Computer Vision, and FastAPI-based backend integration to automate face identification, improve security monitoring, and efficiently manage registered individuals and recognition activities.
