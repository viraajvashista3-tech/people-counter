import cv2

#load pretrained haarcascade classifier for face detector

facecascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

#start video capture from default camera(0)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error. Camera not working")
    exit()

while True:
    ret, frame = cap.read() #capture frame-by-frame

    #if frame is read correctley, ret = true

    if not ret:
        print("Error. Failed to capture image")
        break

    #convert frame to grayscale (face detect is easier on grayscale because less channels)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    #detect faces in grayscale image 

    faces = facecascade.detectMultiScale(gray, scaleFactor = 1.1, minNeighbors = 5, minSize = (30, 30))

    for (x, y, w, h) in faces:
        cv2.circle(frame, (x+87, y+73), 115, (0,255,0), 2)

    #display resulting frame

    font = cv2.FONT_HERSHEY_COMPLEX
    cv2.putText(frame, f"People count: {len(faces)}", (10, 30), font, 1, (255, 0, 0), 2, cv2.LINE_AA)

    cv2.imshow("Face tracking and counting - press Q to quit", frame)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()