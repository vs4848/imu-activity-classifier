#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>

// Streams: millis,ax,ay,az,gx,gy,gz  at 50 Hz, 115200 baud.
// accel in m/s^2, gyro in rad/s.

Adafruit_MPU6050 mpu;
const unsigned long SAMPLE_INTERVAL_MS = 20;  // 50 Hz
unsigned long lastSample = 0;

void setup() {
  Serial.begin(115200);
  delay(500);

  if (!mpu.begin()) {
    while (true) {
      Serial.println("ERR,MPU6050 not found - check wiring (SDA=21, SCL=22)");
      delay(1000);
    }
  }
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
}

void loop() {
  unsigned long now = millis();
  if (now - lastSample < SAMPLE_INTERVAL_MS) return;
  lastSample = now;

  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  Serial.print(now);
  Serial.print(',');
  Serial.print(a.acceleration.x, 4);
  Serial.print(',');
  Serial.print(a.acceleration.y, 4);
  Serial.print(',');
  Serial.print(a.acceleration.z, 4);
  Serial.print(',');
  Serial.print(g.gyro.x, 4);
  Serial.print(',');
  Serial.print(g.gyro.y, 4);
  Serial.print(',');
  Serial.println(g.gyro.z, 4);
}
