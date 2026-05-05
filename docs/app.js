import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.12";

const video = document.getElementById("webcam");
const canvas = document.getElementById("output_canvas");
const ctx = canvas.getContext("2d");
const fpsElement = document.getElementById("fps");
const statusElement = document.getElementById("status");

let handLandmarker = undefined;
let webcamRunning = false;
let lastVideoTime = -1;
let frames = 0;
let lastFpsTime = performance.now();

// Топология скелета
const HAND_CONNECTIONS = [
    [0,1], [1,2], [2,3], [3,4],
    [0,5], [5,6], [6,7], [7,8],
    [0,9], [9,10], [10,11], [11,12],
    [0,13], [13,14], [14,15], [15,16],
    [0,17], [17,18], [18,19], [19,20],
    [5,9], [9,13], [13,17]
];

// Инициализация модели
async function initializeMediaPipe() {
    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.12/wasm"
    );

    handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.7,
        minHandPresenceConfidence: 0.7,
        minTrackingConfidence: 0.6
    });

    statusElement.innerText = "Система готова";
    startCamera();
}

// Запуск камеры
function startCamera() {
    const constraints = {
      video: {
        facingMode: "user",
        width: { ideal: 720 },
        height: { ideal: 1280 }
      }
    }; // Селфи-камера

    navigator.mediaDevices.getUserMedia(constraints).then((stream) => {
        video.srcObject = stream;
        video.addEventListener("loadeddata", predictWebcam);
        webcamRunning = true;
    }).catch((err) => {
        statusElement.innerText = "Ошибка доступа к камере!";
        statusElement.style.color = "red";
        console.error(err);
    });
}

// Главный цикл обработки
async function predictWebcam() {
    // Подгоняем размер канваса под реальное разрешение видео
    if (canvas.width !== video.videoWidth) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
    }

    let startTimeMs = performance.now();

    // Считаем FPS
    frames++;
    if (startTimeMs - lastFpsTime >= 1000) {
        fpsElement.innerText = `FPS: ${frames}`;
        frames = 0;
        lastFpsTime = startTimeMs;
    }

    if (lastVideoTime !== video.currentTime) {
        lastVideoTime = video.currentTime;

        // Инференс нейросети
        const results = handLandmarker.detectForVideo(video, startTimeMs);

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        if (results.landmarks) {
            for (let i = 0; i < results.landmarks.length; i++) {
                const landmarks = results.landmarks[i];
                drawSkeleton(landmarks);
                drawLandmarks(landmarks);
            }
        }
    }

    // Запрашиваем следующий кадр
    if (webcamRunning) {
        window.requestAnimationFrame(predictWebcam);
    }
}

// Отрисовка линий
function drawSkeleton(landmarks) {
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#00C850"; // Зеленый

    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
        const p1 = landmarks[startIdx];
        const p2 = landmarks[endIdx];

        ctx.beginPath();
        ctx.moveTo(p1.x * canvas.width, p1.y * canvas.height);
        ctx.lineTo(p2.x * canvas.width, p2.y * canvas.height);
        ctx.stroke();
    }
}

// Отрисовка точек с картой глубины (Z)
function drawLandmarks(landmarks) {
    for (let i = 0; i < landmarks.length; i++) {
        const lm = landmarks[i];
        const px = lm.x * canvas.width;
        const py = lm.y * canvas.height;

        // Чем больше z, тем дальше точка (от зеленого к синему)
        let t = Math.max(0, Math.min(1, (lm.z + 0.15) / 0.25));
        const r = 0;
        const g = Math.floor(255 * (1 - t));
        const b = Math.floor(255 * t);

        const radius = [4, 8, 12, 16, 20].includes(i) ? 7 : 5; // Кончики пальцев больше

        ctx.beginPath();
        ctx.arc(px, py, radius + 1, 0, 2 * Math.PI);
        ctx.fillStyle = "black"; // Обводка
        ctx.fill();

        ctx.beginPath();
        ctx.arc(px, py, radius, 0, 2 * Math.PI);
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fill();
    }
}

initializeMediaPipe();