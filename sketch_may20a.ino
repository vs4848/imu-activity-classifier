
const int segmentA = 2;
const int segmentB = 3;
const int segmentC = 4;
const int segmentD = 5;
const int segmentE = 6;
const int segmentF = 7;
const int segmentG = 8;

const int switch1 = 9;
const int switch2 = 10;
const int switch3 = 11;

const int birthdayDigits[8] = {0, 7, 1, 3, 2, 0, 0, 8};


const int segments[10][7] = {
  {1, 1, 1, 1, 1, 1, 0},  // 0
  {0, 1, 1, 0, 0, 0, 0},  // 1
  {1, 1, 0, 1, 1, 0, 1},  // 2
  {1, 1, 1, 1, 0, 0, 1},  // 3
  {0, 1, 1, 0, 0, 1, 1},  // 4
  {1, 0, 1, 1, 0, 1, 1},  // 5
  {1, 0, 1, 1, 1, 1, 1},  // 6
  {1, 1, 1, 0, 0, 0, 0},  // 7
  {1, 1, 1, 1, 1, 1, 1},  // 8
  {1, 1, 1, 1, 0, 1, 1}   // 9
};

int segmentPins[7] = {segmentA, segmentB, segmentC, segmentD, segmentE, segmentF, segmentG};

void setup() {
  pinMode(segmentA, OUTPUT);
  pinMode(segmentB, OUTPUT);
  pinMode(segmentC, OUTPUT);
  pinMode(segmentD, OUTPUT);
  pinMode(segmentE, OUTPUT);
  pinMode(segmentF, OUTPUT);
  pinMode(segmentG, OUTPUT);

  pinMode(switch1, INPUT);
  pinMode(switch2, INPUT);
  pinMode(switch3, INPUT);

  Serial.begin(9600);
}

void loop() {
  int bit1 = digitalRead(switch1);
  int bit2 = digitalRead(switch2);
  int bit3 = digitalRead(switch3);


  int digitIndex = (bit3 * 4) + (bit2 * 2) + (bit1 * 1);

  int digitToDisplay = birthdayDigits[digitIndex];

  displayNumber(digitToDisplay);

  Serial.print("Switch position: ");
  Serial.print(digitIndex);
  Serial.print(" -> Birthday digit: ");
  Serial.println(digitToDisplay);

  delay(100); 
}


void displayNumber(int num) {

  for (int i = 0; i < 7; i++) {
    digitalWrite(segmentPins[i], segments[num][i]);
  }
}
