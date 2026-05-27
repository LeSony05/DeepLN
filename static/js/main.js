document.addEventListener('DOMContentLoaded', () => {
    // --- Canvas Setup ---
    const canvas = document.getElementById('drawCanvas');
    const ctx = canvas.getContext('2d');
    let isDrawing = false;

    // Fill canvas with black background initially
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    // Set drawing style
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 15;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const getPos = (e) => {
        const rect = canvas.getBoundingClientRect();
        const clientX = e.clientX || (e.touches && e.touches[0].clientX);
        const clientY = e.clientY || (e.touches && e.touches[0].clientY);
        return {
            x: clientX - rect.left,
            y: clientY - rect.top
        };
    };

    const startDraw = (e) => {
        isDrawing = true;
        const pos = getPos(e);
        ctx.beginPath();
        ctx.moveTo(pos.x, pos.y);
        e.preventDefault();
    };

    const draw = (e) => {
        if (!isDrawing) return;
        const pos = getPos(e);
        ctx.lineTo(pos.x, pos.y);
        ctx.stroke();
        e.preventDefault();
    };

    const stopDraw = () => {
        isDrawing = false;
        ctx.closePath();
    };

    canvas.addEventListener('mousedown', startDraw);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', stopDraw);
    canvas.addEventListener('mouseout', stopDraw);
    
    canvas.addEventListener('touchstart', startDraw, {passive: false});
    canvas.addEventListener('touchmove', draw, {passive: false});
    canvas.addEventListener('touchend', stopDraw);

    // --- Buttons ---
    const btnClear = document.getElementById('btnClear');
    const btnPredictDraw = document.getElementById('btnPredictDraw');
    
    btnClear.addEventListener('click', () => {
        ctx.fillStyle = 'black';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        hideResults();
    });

    btnPredictDraw.addEventListener('click', async () => {
        const dataURL = canvas.toDataURL('image/png');
        await sendPrediction('/predict-auto', JSON.stringify({ image: dataURL }), 'application/json', btnPredictDraw);
    });

    // --- File Upload Setup ---
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const previewImg = document.getElementById('previewImg');
    const btnUploadPredict = document.getElementById('btnUploadPredict');
    let selectedFile = null;

    const handleFile = (file) => {
        if (!file || !file.type.startsWith('image/')) return;
        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            previewImg.style.display = 'block';
        };
        reader.readAsDataURL(file);
    };

    uploadArea.addEventListener('click', () => fileInput.click());
    
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFile(e.target.files[0]);
        }
    });

    btnUploadPredict.addEventListener('click', async () => {
        if (!selectedFile) {
            alert('Please select an image first!');
            return;
        }
        const formData = new FormData();
        formData.append('file', selectedFile);
        await sendPrediction('/upload-auto', formData, null, btnUploadPredict);
    });

    // --- Core Logic ---
    const resultsContainer = document.getElementById('resultsContainer');
    const mainPrediction = document.getElementById('mainPrediction');
    const confidenceText = document.getElementById('confidenceText');
    const digitsDetail = document.getElementById('digitsDetail');

    function hideResults() {
        resultsContainer.style.display = 'none';
    }

    async function sendPrediction(endpoint, bodyData, contentType, btnElem) {
        const originalText = btnElem.innerText;
        btnElem.innerHTML = '<div class="loader" style="display:block"></div>';
        btnElem.disabled = true;

        try {
            const headers = {};
            if (contentType) {
                headers['Content-Type'] = contentType;
            }

            const response = await fetch(endpoint, {
                method: 'POST',
                headers: headers,
                body: bodyData
            });

            const result = await response.json();
            
            if (!response.ok) {
                throw new Error(result.error || 'Failed to predict');
            }

            showResults(result);

            // Update preview if the server sent one (for upload)
            if (result.preview) {
                previewImg.src = result.preview;
                previewImg.style.display = 'block';
            }

        } catch (error) {
            alert('Error: ' + error.message);
        } finally {
            btnElem.innerText = originalText;
            btnElem.disabled = false;
        }
    }

    function showResults(data) {
        mainPrediction.innerText = data.full_number;
        confidenceText.innerText = `Average Confidence: ${data.avg_confidence}% (${data.count} digits found)`;
        
        digitsDetail.innerHTML = '';
        data.digits.forEach(d => {
            const el = document.createElement('div');
            el.className = 'digit-badge';
            el.innerHTML = `
                <div class="num">${d.digit}</div>
                <div class="conf">${d.confidence}%</div>
            `;
            digitsDetail.appendChild(el);
        });

        resultsContainer.style.display = 'block';
        resultsContainer.scrollIntoView({ behavior: 'smooth' });
    }
});
