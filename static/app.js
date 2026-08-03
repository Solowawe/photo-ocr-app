/* ============================================================
   Photo OCR App — Client-side Logic (Single + Batch OCR)
   ============================================================ */

(function () {
    "use strict";

    // ============================================================
    // DOM элементы
    // ============================================================
    const uploadArea = document.getElementById("uploadArea");
    const fileInput = document.getElementById("fileInput");
    const selectBtn = document.getElementById("selectBtn");
    const uploadHint = document.getElementById("uploadHint");

    // Одиночный режим
    const fileInfo = document.getElementById("fileInfo");
    const fileName = document.getElementById("fileName");
    const changeFileBtn = document.getElementById("changeFileBtn");
    const previewContainer = document.getElementById("previewContainer");
    const imagePreview = document.getElementById("imagePreview");

    // Пакетный режим
    const fileList = document.getElementById("fileList");
    const fileListCount = document.getElementById("fileListCount");
    const fileListItems = document.getElementById("fileListItems");
    const clearFilesBtn = document.getElementById("clearFilesBtn");

    // Переключатель режимов
    const modeSingle = document.getElementById("modeSingle");
    const modeBatch = document.getElementById("modeBatch");

    // Общие
    const processBtn = document.getElementById("processBtn");
    const progressSection = document.getElementById("progressSection");
    const progressFill = document.getElementById("progressFill");
    const progressText = document.getElementById("progressText");
    const batchProgress = document.getElementById("batchProgress");
    const batchProgressText = document.getElementById("batchProgressText");
    const resultsSection = document.getElementById("resultsSection");
    const errorSection = document.getElementById("errorSection");
    const errorText = document.getElementById("errorText");
    const ocrText = document.getElementById("ocrText");
    const textResult = document.querySelector(".text-result");
    const statChars = document.getElementById("statChars");
    const statLines = document.getElementById("statLines");
    const statTables = document.getElementById("statTables");
    const statFiles = document.getElementById("statFiles");
    const tablesContainer = document.getElementById("tablesContainer");
    const fileTabs = document.getElementById("fileTabs");
    const copyTextBtn = document.getElementById("copyTextBtn");
    const downloadExcelBtn = document.getElementById("downloadExcelBtn");
    const downloadWordBtn = document.getElementById("downloadWordBtn");

    // ============================================================
    // Состояние
    // ============================================================
    let currentMode = "single"; // "single" | "batch"
    let selectedFile = null;    // для single
    let selectedFiles = [];     // для batch
    let lastResult = null;      // последний ответ от сервера
    let lastBatchResults = [];  // массив результатов для batch

    // Движок всегда Yandex OCR + GPT
    const ENGINE = "yandex_gpt";

    // ============================================================
    // Переключение режимов: single / batch
    // ============================================================

    function setMode(mode) {
        currentMode = mode;

        // Обновляем кнопки
        modeSingle.classList.toggle("active", mode === "single");
        modeBatch.classList.toggle("active", mode === "batch");

        // Сбрасываем состояние
        resetFileSelection();

        // Меняем подсказку и атрибут multiple
        if (mode === "batch") {
            uploadHint.textContent = "Поддерживаются JPG, PNG, BMP, TIFF — можно выбрать несколько";
            fileInput.multiple = true;
            selectBtn.textContent = "Выбрать файлы";
        } else {
            uploadHint.textContent = "Поддерживаются JPG, PNG, BMP, TIFF";
            fileInput.multiple = false;
            selectBtn.textContent = "Выбрать файл";
        }
    }

    modeSingle.addEventListener("click", () => setMode("single"));
    modeBatch.addEventListener("click", () => setMode("batch"));

    // ============================================================
    // Управление загрузкой файла
    // ============================================================

    // Drag & Drop
    uploadArea.addEventListener("dragover", (e) => {
        e.preventDefault();
        uploadArea.classList.add("drag-over");
    });

    uploadArea.addEventListener("dragleave", () => {
        uploadArea.classList.remove("drag-over");
    });

    uploadArea.addEventListener("drop", (e) => {
        e.preventDefault();
        uploadArea.classList.remove("drag-over");
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            if (currentMode === "batch") {
                handleFilesSelect(Array.from(files));
            } else {
                handleFileSelect(files[0]);
            }
        }
    });

    // Клик по области загрузки
    uploadArea.addEventListener("click", () => {
        fileInput.click();
    });

    selectBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            if (currentMode === "batch") {
                handleFilesSelect(Array.from(e.target.files));
            } else {
                handleFileSelect(e.target.files[0]);
            }
        }
    });

    changeFileBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        resetFileSelection();
    });

    clearFilesBtn.addEventListener("click", () => {
        resetFileSelection();
    });

    // ============================================================
    // Обработка выбора файлов
    // ============================================================

    function handleFileSelect(file) {
        const allowedExts = ["jpg", "jpeg", "png", "bmp", "tiff", "tif"];
        const ext = file.name.split(".").pop().toLowerCase();

        if (!allowedExts.includes(ext)) {
            showError("Неподдерживаемый формат файла. Используйте JPG, PNG, BMP или TIFF.");
            return;
        }

        selectedFile = file;
        fileName.textContent = `📎 ${file.name} (${formatFileSize(file.size)})`;
        fileInfo.style.display = "flex";
        uploadArea.style.display = "none";
        fileList.style.display = "none";
        processBtn.style.display = "block";
        processBtn.textContent = "🔍 Распознать";
        hideError();
        hideResults();

        // Показываем предпросмотр
        showPreview(file);
    }

    function showPreview(file) {
        const reader = new FileReader();
        reader.onload = function (e) {
            imagePreview.src = e.target.result;
            previewContainer.style.display = "block";
        };
        reader.readAsDataURL(file);
    }

    function hidePreview() {
        previewContainer.style.display = "none";
        imagePreview.src = "";
    }

    function handleFilesSelect(files) {
        const allowedExts = ["jpg", "jpeg", "png", "bmp", "tiff", "tif"];
        const validFiles = [];

        files.forEach(file => {
            const ext = file.name.split(".").pop().toLowerCase();
            if (allowedExts.includes(ext)) {
                if (!selectedFiles.some(f => f.name === file.name && f.size === file.size)) {
                    validFiles.push(file);
                }
            }
        });

        if (validFiles.length === 0) {
            showError("Нет подходящих файлов. Используйте JPG, PNG, BMP или TIFF.");
            return;
        }

        selectedFiles = selectedFiles.concat(validFiles);
        updateFileListUI();
        hideError();
        hideResults();
    }

    function removeFileFromBatch(index) {
        selectedFiles.splice(index, 1);
        updateFileListUI();
    }

    function updateFileListUI() {
        if (selectedFiles.length === 0) {
            resetFileSelection();
            return;
        }

        fileListCount.textContent = `Выбрано файлов: ${selectedFiles.length}`;
        fileListItems.innerHTML = "";

        selectedFiles.forEach((file, index) => {
            const li = document.createElement("li");
            li.className = "file-list-item";

            const icon = document.createElement("span");
            icon.className = "file-list-icon";
            icon.textContent = "🖼️";

            const name = document.createElement("span");
            name.className = "file-list-name";
            name.textContent = file.name;

            const size = document.createElement("span");
            size.className = "file-list-size";
            size.textContent = formatFileSize(file.size);

            const removeBtn = document.createElement("button");
            removeBtn.className = "file-list-remove";
            removeBtn.textContent = "✕";
            removeBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                removeFileFromBatch(index);
            });

            li.appendChild(icon);
            li.appendChild(name);
            li.appendChild(size);
            li.appendChild(removeBtn);
            fileListItems.appendChild(li);
        });

        fileList.style.display = "block";
        uploadArea.style.display = "none";
        fileInfo.style.display = "none";
        processBtn.style.display = "block";
        processBtn.textContent = `🔍 Распознать (${selectedFiles.length} файлов)`;
    }

    function resetFileSelection() {
        selectedFile = null;
        selectedFiles = [];
        fileInfo.style.display = "none";
        fileList.style.display = "none";
        uploadArea.style.display = "block";
        processBtn.style.display = "none";
        fileInput.value = "";
        hideResults();
        hideError();
        hidePreview();
    }

    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
        return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    }

    // ============================================================
    // Обработка изображения (OCR)
    // ============================================================

    processBtn.addEventListener("click", async () => {
        if (currentMode === "batch" && selectedFiles.length > 0) {
            await processBatch();
        } else if (currentMode === "single" && selectedFile) {
            await processSingle();
        }
    });

    async function processSingle() {
        showProgress();
        hideError();
        hideResults();

        try {
            const formData = new FormData();
            formData.append("image", selectedFile);
            formData.append("engine", ENGINE);

            simulateProgress();

            const response = await fetch("/api/ocr", {
                method: "POST",
                body: formData,
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.error || "Ошибка сервера");
            }

            lastResult = result;
            lastBatchResults = [];
            displaySingleResult(result);
        } catch (error) {
            showError(error.message);
        } finally {
            hideProgress();
        }
    }

    async function processBatch() {
        showProgress();
        batchProgress.style.display = "block";
        hideError();
        hideResults();

        try {
            const formData = new FormData();
            selectedFiles.forEach(file => {
                formData.append("images", file);
            });
            formData.append("engine", ENGINE);

            simulateBatchProgress(selectedFiles.length);

            const response = await fetch("/api/ocr/batch", {
                method: "POST",
                body: formData,
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.error || "Ошибка сервера");
            }

            lastResult = result;
            lastBatchResults = result.results || [];
            displayBatchResult(result);
        } catch (error) {
            showError(error.message);
        } finally {
            hideProgress();
            batchProgress.style.display = "none";
        }
    }

    // ============================================================
    // Прогресс
    // ============================================================

    function simulateProgress() {
        let progress = 0;
        progressFill.style.width = "0%";
        progressFill.classList.add("loading");

        const interval = setInterval(() => {
            if (progress < 90) {
                progress += Math.random() * 15;
                if (progress > 90) progress = 90;
                progressFill.style.width = progress + "%";
                progressText.textContent = `Обработка... ${Math.round(progress)}%`;
            }
        }, 500);

        processBtn._progressInterval = interval;
    }

    function simulateBatchProgress(totalFiles) {
        let progress = 0;
        progressFill.style.width = "0%";
        progressFill.classList.add("loading");

        const interval = setInterval(() => {
            if (progress < 90) {
                progress += Math.random() * 10;
                if (progress > 90) progress = 90;
                progressFill.style.width = progress + "%";
                progressText.textContent = `Обработка... ${Math.round(progress)}%`;
            }
        }, 500);

        processBtn._progressInterval = interval;
        updateBatchProgressText(0, totalFiles);
    }

    function updateBatchProgressText(done, total) {
        if (batchProgressText) {
            batchProgressText.textContent = `Обработано: ${done} из ${total} файлов`;
        }
    }

    function stopProgressSimulation() {
        if (processBtn._progressInterval) {
            clearInterval(processBtn._progressInterval);
            processBtn._progressInterval = null;
        }
        progressFill.classList.remove("loading");
    }

    // ============================================================
    // Отображение результатов (одиночный файл)
    // ============================================================

    function displaySingleResult(result) {
        statChars.textContent = result.stats.text_length.toLocaleString();
        statLines.textContent = result.stats.lines_count.toLocaleString();
        statTables.textContent = result.stats.tables_count;
        statFiles.textContent = "1";
        statFiles.style.display = "flex";

        // Прячем табы файлов
        fileTabs.style.display = "none";

        // Таблицы
        const hasTables = result.tables && result.tables.length > 0;
        tablesContainer.innerHTML = "";
        if (hasTables) {
            result.tables.forEach((table, index) => {
                const tableEl = createTableElement(table, index);
                tablesContainer.appendChild(tableEl);
            });
        }

        // Текст — показываем, если есть текст вне таблиц
        const hasText = result.text && result.text.trim();
        if (hasText) {
            textResult.style.display = "block";
            ocrText.textContent = result.text;
        } else {
            textResult.style.display = "none";
        }

        // Ссылки на скачивание
        setDownloadLinks(result);

        showResults();
    }

    // ============================================================
    // Отображение результатов (пакетная обработка)
    // ============================================================

    function displayBatchResult(result) {
        const results = result.results || [];

        // Статистика общая
        statChars.textContent = result.stats.text_length.toLocaleString();
        statLines.textContent = result.stats.lines_count.toLocaleString();
        statTables.textContent = result.stats.tables_count;
        statFiles.textContent = result.stats.files_count;
        statFiles.style.display = "flex";

        // Табы для переключения между файлами
        buildFileTabs(results);

        // Показываем первый файл по умолчанию
        showFileResult(results, 0);

        // Ссылки на скачивание (общие)
        setDownloadLinks(result);

        showResults();
    }

    function buildFileTabs(results) {
        fileTabs.style.display = "flex";
        fileTabs.innerHTML = "";

        results.forEach((fileResult, index) => {
            const tab = document.createElement("button");
            tab.className = "file-tab" + (index === 0 ? " active" : "");
            const icon = fileResult.success ? "✅" : "❌";
            tab.textContent = `${icon} ${fileResult.filename}`;
            tab.title = fileResult.success
                ? `${fileResult.stats.text_length} символов, ${fileResult.stats.tables_count} таблиц`
                : (fileResult.error || "Ошибка");

            // Drag-and-drop для перестановки табов
            tab.draggable = true;
            tab.dataset.index = index;

            tab.addEventListener("dragstart", (e) => {
                e.dataTransfer.setData("text/plain", index);
                tab.classList.add("dragging");
                // Чтобы Firefox не показывал миниатюру текста
                e.dataTransfer.effectAllowed = "move";
            });

            tab.addEventListener("dragend", () => {
                tab.classList.remove("dragging");
                document.querySelectorAll(".file-tab").forEach(t => t.classList.remove("drag-over"));
            });

            tab.addEventListener("dragover", (e) => {
                e.preventDefault();
                e.dataTransfer.dropEffect = "move";
                document.querySelectorAll(".file-tab").forEach(t => t.classList.remove("drag-over"));
                tab.classList.add("drag-over");
            });

            tab.addEventListener("dragleave", () => {
                tab.classList.remove("drag-over");
            });

            tab.addEventListener("drop", (e) => {
                e.preventDefault();
                tab.classList.remove("drag-over");
                const fromIndex = parseInt(e.dataTransfer.getData("text/plain"), 10);
                const toIndex = parseInt(tab.dataset.index, 10);
                if (fromIndex === toIndex) return;

                // Переставляем в массиве results
                const [moved] = results.splice(fromIndex, 1);
                results.splice(toIndex, 0, moved);

                // Перестраиваем табы
                buildFileTabs(results);

                // Активируем таб на позиции toIndex
                const tabs = document.querySelectorAll(".file-tab");
                if (tabs[toIndex]) {
                    tabs[toIndex].classList.add("active");
                    showFileResult(results, toIndex);
                }
            });

            tab.addEventListener("click", () => {
                document.querySelectorAll(".file-tab").forEach(t => t.classList.remove("active"));
                tab.classList.add("active");
                showFileResult(results, index);
            });
            fileTabs.appendChild(tab);
        });
    }

    function showFileResult(results, index) {
        const fileResult = results[index];
        if (!fileResult) return;

        if (!fileResult.success) {
            ocrText.textContent = `❌ Ошибка: ${fileResult.error || "Неизвестная ошибка"}`;
            tablesContainer.innerHTML = "";
            textResult.style.display = "block";
            return;
        }

        // Таблицы текущего файла
        tablesContainer.innerHTML = "";
        if (fileResult.tables && fileResult.tables.length > 0) {
            fileResult.tables.forEach((table, tIndex) => {
                const tableEl = createTableElement(table, tIndex);
                tablesContainer.appendChild(tableEl);
            });
        }

        // Текст — показываем, если есть текст вне таблиц
        const hasText = fileResult.text && fileResult.text.trim();
        if (hasText) {
            textResult.style.display = "block";
            ocrText.textContent = fileResult.text;
        } else {
            textResult.style.display = "none";
        }
    }

    // ============================================================
    // Создание HTML-таблицы
    // ============================================================

    function createTableElement(table, index) {
        const container = document.createElement("div");
        container.className = "table-result";

        const title = document.createElement("h3");
        title.textContent = `📊 Таблица ${index + 1} (${table.headers.length} колонок, ${table.rows.length} строк)`;
        container.appendChild(title);

        const wrapper = document.createElement("div");
        wrapper.className = "table-wrapper";

        const htmlTable = document.createElement("table");

        // Заголовки
        const thead = document.createElement("thead");
        const headerRow = document.createElement("tr");
        table.headers.forEach((header) => {
            const th = document.createElement("th");
            th.textContent = header || "(без названия)";
            headerRow.appendChild(th);
        });
        thead.appendChild(headerRow);
        htmlTable.appendChild(thead);

        // Строки данных
        const tbody = document.createElement("tbody");
        table.rows.forEach((row) => {
            const tr = document.createElement("tr");
            const cells = [...row];
            while (cells.length < table.headers.length) {
                cells.push("");
            }
            cells.slice(0, table.headers.length).forEach((cell) => {
                const td = document.createElement("td");
                td.textContent = cell || "";
                tr.appendChild(td);
            });
            tbody.appendChild(tr);
        });
        htmlTable.appendChild(tbody);

        wrapper.appendChild(htmlTable);
        container.appendChild(wrapper);

        return container;
    }

    // ============================================================
    // Ссылки на скачивание
    // ============================================================

    function setDownloadLinks(result) {
        if (result.excel_url) {
            downloadExcelBtn.href = result.excel_url;
            downloadExcelBtn.style.display = "inline-flex";
        } else {
            downloadExcelBtn.style.display = "none";
        }

        if (result.word_url) {
            downloadWordBtn.href = result.word_url;
            downloadWordBtn.style.display = "inline-flex";
        } else {
            downloadWordBtn.style.display = "none";
        }
    }

    // ============================================================
    // Копирование текста
    // ============================================================

    copyTextBtn.addEventListener("click", async () => {
        const text = ocrText.textContent;
        if (!text) return;

        try {
            await navigator.clipboard.writeText(text);
            copyTextBtn.textContent = "✅ Скопировано!";
            setTimeout(() => {
                copyTextBtn.textContent = "📋 Копировать текст";
            }, 2000);
        } catch (err) {
            const textarea = document.createElement("textarea");
            textarea.value = text;
            document.body.appendChild(textarea);
            textarea.select();
            document.execCommand("copy");
            document.body.removeChild(textarea);
            copyTextBtn.textContent = "✅ Скопировано!";
            setTimeout(() => {
                copyTextBtn.textContent = "📋 Копировать текст";
            }, 2000);
        }
    });

    // ============================================================
    // Утилиты
    // ============================================================

    function showProgress() {
        progressSection.style.display = "block";
        progressFill.style.width = "0%";
        progressText.textContent = "Подготовка...";
        processBtn.disabled = true;
        processBtn.textContent = "⏳ Обработка...";
    }

    function hideProgress() {
        stopProgressSimulation();
        progressFill.style.width = "100%";
        progressText.textContent = "Готово!";
        setTimeout(() => {
            progressSection.style.display = "none";
        }, 500);
        processBtn.disabled = false;
        if (currentMode === "batch" && selectedFiles.length > 0) {
            processBtn.textContent = `🔍 Распознать (${selectedFiles.length} файлов)`;
        } else {
            processBtn.textContent = "🔍 Распознать";
        }
    }

    function showResults() {
        resultsSection.style.display = "block";
        resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    function hideResults() {
        resultsSection.style.display = "none";
    }

    function showError(message) {
        errorText.textContent = message;
        errorSection.style.display = "block";
        errorSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    function hideError() {
        errorSection.style.display = "none";
    }

    // ============================================================
    // Инициализация
    // ============================================================

    // По умолчанию скрываем statFiles (показываем только при batch)
    statFiles.style.display = "none";

    console.log("Photo OCR App initialized (Single + Batch mode, Yandex OCR + GPT)");
})();