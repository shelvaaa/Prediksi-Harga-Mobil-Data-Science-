# Gunakan image Python resmi
FROM python:3.10-slim

# Tentukan direktori kerja di dalam container
WORKDIR /app

# Salin file requirements dan instal library
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin semua file proyek ke dalam container
COPY . .

# Jalankan aplikasi menggunakan Gunicorn
# Port default Hugging Face adalah 7860
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app"]