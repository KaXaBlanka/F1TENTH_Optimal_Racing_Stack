import gym
import numpy as np
import time
import math
import csv
import os

# Pure Pursuit Ayarları
LOOKAHEAD_DISTANCE = 1.0  # Aracın ne kadar uzağa bakarak hedef seçeceği (Metre)
WHEELBASE = 0.33          # F1TENTH aracının dingil mesafesi (Metre)
SPEED = 3.0               # Otonom sürüş hızı

def load_waypoints(filename):
    """CSV dosyasından x ve y koordinatlarını okur."""
    waypoints = []
    if not os.path.exists(filename):
        print(f"HATA KRİTİK: {filename} dosyası bulunamadı!")
        print("Lütfen dosyanın yerini ve adını kontrol edin.")
        return None
        
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        next(reader) # Başlık satırını atla
        for row in reader:
            if row: 
                waypoints.append([float(row[0]), float(row[1])])
                
    print(f"Başarılı: Toplam {len(waypoints)} rota noktası yüklendi.")
    return np.array(waypoints)

def get_pure_pursuit_action(pose_x, pose_y, pose_theta, waypoints):
    """Otonom direksiyon açısını hesaplar."""
    distances = np.linalg.norm(waypoints - np.array([pose_x, pose_y]), axis=1)
    closest_idx = np.argmin(distances)
    
    target_idx = closest_idx
    for i in range(closest_idx, len(waypoints)):
        dist = np.linalg.norm(waypoints[i] - np.array([pose_x, pose_y]))
        if dist > LOOKAHEAD_DISTANCE:
            target_idx = i
            break
            
    if target_idx == len(waypoints) - 1:
        target_idx = 0
        
    target_x, target_y = waypoints[target_idx]
    
    dx = target_x - pose_x
    dy = target_y - pose_y
    target_angle = math.atan2(dy, dx)
    
    alpha = target_angle - pose_theta
    alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
    
    steering_angle = math.atan2(2.0 * WHEELBASE * math.sin(alpha), LOOKAHEAD_DISTANCE)
    steering_angle = np.clip(steering_angle, -0.4, 0.4)
    
    return np.array([[steering_angle, SPEED]])

def main():
    # DOSYA YOLU KONTROLÜ (Senin klasör ismine göre burayı düzenle)
    # Eğer klasör adı 'maps' ise "Src/maps/referans_cizgi.csv" yapabilirsin.
    csv_path = "Src/Map/referans_cizgi.csv" 
    
    waypoints = load_waypoints(csv_path)
    if waypoints is None:
        return # Dosya yoksa programı durdur

    env = gym.make('f110_gym:f110-v0', map="Src/Map/Spa_map", map_ext=".png", num_agents=1)
    
    # Aracı tam olarak senin kaydettiğin ilk noktanın üzerinde başlatalım (Duvara çarpmasın)
    ilk_x = waypoints[0][0]
    ilk_y = waypoints[0][1]
    initial_pose = np.array([[ilk_x, ilk_y, math.pi]]) 
    
    obs, step_reward, done, info = env.reset(initial_pose)
    env.render()

    print("Otonom Sürüş Başlıyor! Araç rotayı takip ediyor...")
    
    while not done:
        pose_x = obs['poses_x'][0]
        pose_y = obs['poses_y'][0]
        pose_theta = obs['poses_theta'][0]
        
        action = get_pure_pursuit_action(pose_x, pose_y, pose_theta, waypoints)
        
        obs, step_reward, done, info = env.step(action)
        env.render(mode='human')
        
        if info.get('collisions', [False])[0]:
            print("Kaza! Araba rotadan çıktı veya duvara sürttü.")
            break
            
        time.sleep(0.01)

    env.close()

if __name__ == '__main__':
    main()