

import cv2
import numpy as np
import time

from utils import read_video, save_video
from trackers import Tracker 
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistance_Estimator

def main():
    # Read video
    video_frames = read_video('input_videos/08fd33_4.mp4')

    


    #Intialize tracker
    tracker = Tracker('models/best.pt')

    tracks = tracker.get_object_tracker(video_frames, 
                                        read_from_stub=True, 
                                        stub_path='stubs/tracks_stubs.pkl')

    # Getting object positions
    tracker.add_position_to_tracks(tracks)


    # Adding camera movement estimator
    # Initialising by first frame
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(video_frames,
                                                                              read_from_stub=True,
                                                                              stub_path='stubs/camera_movement_stub.pkl')
    # Calling adjust camera position
    camera_movement_estimator.add_adjust_positions_to_tracks(tracks, camera_movement_per_frame)
    

    # View Transformer
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)


    #Interpolate ball position
    tracks["ball"] = tracker.interpolate_ball_position(tracks["ball"])

    #Speed and distance estimator
    speed_and_distance_estimator = SpeedAndDistance_Estimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # Assigning player teams
    team_assigner = TeamAssigner()  # initialising team assigner
    # assigning team their colours and by giving them first frame and tracks of player in first frame
    team_assigner.assign_team_color(video_frames[0],
                                    tracks['players'][0])


    # Looping over each player in each frame and assigning them to colour team
    for frame_num, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num],
                                                 track['bbox'], player_id)
            tracks['players'][frame_num][player_id]['team'] = team
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]
        

    # Assign ball acquisition
    player_assigner = PlayerBallAssigner()
    team_ball_control = []
    for frame_num, player_track in enumerate(tracks['players']):
        ball_bbox = tracks['ball'][frame_num][1]['bbox']
        assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)

        if assigned_player != -1:
            tracks['players'][frame_num][assigned_player]['has_ball'] = True
            # we getting tracks of players of frame numbers and then assign team player with team
            team_ball_control.append(
                tracks['players'][frame_num][assigned_player]['team'])
        else:
            # last person who has the ball
            team_ball_control.append(team_ball_control[-1])

    team_ball_control = np.array(team_ball_control)

    # #save cropped image 
    # for track_id, player in tracks['players'][0].items():
    #     bbox = player['bbox']
    #     frame = video_frames[0]

    #     # crop bbox from frame
    #     cropped_image = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):bbox[2]]

    #     # save the cropped image
    #     cv2.imwrite(f'output_videos/cropped_img.jpg',cropped_image)
    #     break


    #----------------------------------Draw output
    ## Draw object Trakcs
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)

    ## Draw camera movement
    output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames, camera_movement_per_frame)

    ## Draw Speed and distance
    speed_and_distance_estimator.draw_speed_and_distance(output_video_frames,tracks)

    #Save video
    save_video(output_video_frames,'output_videos/output_video.avi')



if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    runtime = end_time - start_time

    hours, remainder = divmod(runtime, 3600)
    minutes, seconds = divmod(remainder, 60)

    print("Finished running")
    print(f"Runtime: {int(hours):02}:{int(minutes):02}:{int(round(seconds)):02} (h:m:s)")