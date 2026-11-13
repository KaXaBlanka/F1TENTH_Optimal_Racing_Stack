import gym
import numpy as np
import time
import math
import csv
from pynput import keyboard

# Global değişkenler
current_speed = 0.0
current_steering = 0.0

def on_press(key):
    global current_speed, current_steering
    try:
        if key.char == 'w':
            current_speed = 3.0  # Kayıt yaparken daha kontrollü sürmen için hızı biraz düşürdüm
        elif key.char == 's':
            current_speed = -2.0
        elif key.char == 'a':
            current_steering = 0.5
        elif key.char == 'd':
            current_steering = -0.5
    except AttributeError:
        pass

def on_release(key):
    global current_speed, current_steering
    try:
        if key.char in ['w', 's']:
            current_speed = 0.0
        elif key.char in ['a', 'd']:
            current_steering = 0.0
    except AttributeError:
        pass

def main():
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    # Load initial spawn pose from optimal_raceline.csv (Row 0) if available
    raceline_csv = "Src/Map/optimal_raceline.csv"
    if not os.path.exists(raceline_csv):
        raceline_csv = "Src/Map/spa_track.csv"
    
    if os.path.exists(raceline_csv):
        pts = []
        with open(raceline_csv, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if row:
                    pts.append([float(row[0]), float(row[1])])
                if len(pts) >= 5:
                    break
        pts = np.array(pts)
        x0, y0 = pts[0, 0], pts[0, 1]
        # Average heading of first 3-5 waypoints
        dx = np.mean(pts[1:, 0] - pts[:-1, 0])
        dy = np.mean(pts[1:, 1] - pts[:-1, 1])
        theta0 = math.atan2(dy, dx)
        print(f"Loaded initial pose from {raceline_csv}: ({x0:.2f}, {y0:.2f}), θ0={math.degrees(theta0):.1f}°")
    else:
        x0, y0, theta0 = 0.0, 0.0, math.pi

    env = gym.make('f110_gym:f110-v0', map="Src/Map/Spa_map", map_ext=".png", num_agents=1)
    initial_pose = np.array([[x0, y0, theta0]]) 
    
    obs, step_reward, done, info = env.reset(initial_pose)
    env.render()

    print("Simülasyon hazır!")
    print("DİKKAT: Referans çizgi kaydediliyor. Lütfen pistin ortasından, duvarlara çarpmadan 1 tam tur atın.")
    
    # CSV dosyasını oluştur ve başlıkları yaz
    with open('referans_cizgi.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['x_m', 'y_m']) # Sütun isimleri: Metre cinsinden X ve Y
        
        last_recorded_x = obs['poses_x'][0]
        last_recorded_y = obs['poses_y'][0]
        record_threshold = 0.5 # Her 0.5 metrede bir nokta kaydet (Çok sık kaydedersek veri şişer)
        
        # İlk noktayı kaydet
        writer.writerow([last_recorded_x, last_recorded_y])

        while not done:
            action = np.array([[current_steering, current_speed]])
            obs, step_reward, done, info = env.step(action)
            
            env.render(mode='human')
            
            # Aracın anlık konumunu al
            current_x = obs['poses_x'][0]
            current_y = obs['poses_y'][0]
            
            # Son kaydedilen noktaya olan uzaklığı hesapla (Pisagor)
            dist = math.sqrt((current_x - last_recorded_x)**2 + (current_y - last_recorded_y)**2)
            
            # Eğer araç 0.5 metreden fazla ilerlediyse yeni konumu kaydet
            if dist >= record_threshold:
                writer.writerow([current_x, current_y])
                last_recorded_x = current_x
                last_recorded_y = current_y
                # Terminalde kaydedildiğini görebilirsin
                print(f"Nokta Kaydedildi: X={current_x:.2f}, Y={current_y:.2f}")
            
            if info.get('collisions', [False])[0]:
                print("Kaza yaptın! Veri bozulmuş olabilir, baştan başlamak en iyisi.")
                obs, step_reward, done, info = env.reset(initial_pose)
                # Kaza durumunda dosyayı temizleyip baştan başlatmak gerekir ama şimdilik manuel çıkıp tekrar çalıştırabilirsin.
                done = False
                
            time.sleep(0.01)

    env.close()

if __name__ == '__main__':
    main()